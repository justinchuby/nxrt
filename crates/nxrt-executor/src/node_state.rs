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
pub struct NodeRunStateRegistry(Registry);

struct DeclaredState {
    schema: &'static str,
    codec: Arc<dyn NodeRunState>,
}

enum Registry {
    // The table is immutable even though each codec owns mutable state.
    Complete(BTreeMap<NodeId, DeclaredState>),
    // Ordinary execution may still discover a codec on a source node.
    Unknown {
        ids: BTreeSet<NodeId>,
        states: Mutex<BTreeMap<NodeId, Arc<dyn NodeRunState>>>,
        failure: InventoryFailure,
    },
}

impl NodeRunStateRegistry {
    fn admitted(&self) -> Result<&BTreeMap<NodeId, DeclaredState>> {
        match &self.0 {
            Registry::Complete(states) => Ok(states),
            Registry::Unknown { failure, .. } => Err(RuntimeError::NodeExecutionStateInventory {
                node: failure.node.clone(),
                source: Arc::clone(&failure.source),
            }),
        }
    }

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
        let states = match &registry.0 {
            Registry::Complete(states) => {
                let DeclaredState { schema, codec } = states.get(&node).ok_or_else(undeclared)?;
                if *schema != initial.portable_schema() || *schema != codec.portable_schema() {
                    return Err(EpError::KernelFailed(format!(
                        "node #{} kernel state schema '{}' or retained schema '{}' differs from logical schema '{schema}'. Preserve semantic state identity in provider rewrites",
                        node.0,
                        initial.portable_schema(),
                        codec.portable_schema()
                    )));
                }
                return Ok(Arc::clone(codec));
            }
            Registry::Unknown { ids, .. } if !ids.contains(&node) => {
                return Err(EpError::KernelFailed(format!(
                    "mutable compiled node #{} has no logical source identity. Preserve semantic-node provenance in provider rewrites",
                    node.0
                )));
            }
            Registry::Unknown { states, .. } => states,
        };
        let mut states = states.lock().map_err(|_| EpError::KernelFailed(
            "logical semantic-state registry is poisoned. Reload this session before executing or restoring it".into()))?;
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
        // An independent logical root or a child template has no selected
        // executor yet. Resolve claims lazily in this graph's own ID space.
        let mut claims = None;
        Self::collect(graph, inherited, provider, |id| {
            let owners = match &claims {
                Some(owners) => owners,
                None => claims.insert(nxrt_ep_api::GraphKernelClaims::query(provider, graph)?),
            };
            Ok(owners.contains(id))
        })
    }

    fn collect(
        graph: &Graph,
        inherited: &HashMap<String, u64>,
        provider: &dyn ExecutionProvider,
        mut graph_kernel: impl FnMut(NodeId) -> nxrt_ep_api::Result<bool>,
    ) -> Self {
        let mut states = BTreeMap::new();
        let mut failure = None;
        let mut ownership_failed = false;
        for (id, node) in graph.nodes().iter() {
            if is_control_flow_op(&node.op_type, node.domain()) {
                if ownership_failed {
                    continue;
                }
                match graph_kernel(id) {
                    Ok(false) => continue,
                    Ok(true) => {}
                    Err(error) => {
                        // An unknown owner cannot certify portable state.
                        // Keep collecting independent leaf codecs for ordinary
                        // execution without retrying this graph's failed query.
                        failure.get_or_insert((id, error));
                        ownership_failed = true;
                        continue;
                    }
                }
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
        graph_kernel: impl Fn(NodeId) -> bool,
    ) -> Option<Arc<Self>> {
        let imports = graph.opset_imports();
        let inventory =
            Inventory::collect(graph, imports, provider.as_ref(), |id| Ok(graph_kernel(id)));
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
        let registry = Arc::new(NodeRunStateRegistry(if let Some(failure) = failure {
            Registry::Unknown {
                ids: graph.nodes().keys().collect(),
                states: Mutex::new(inventory.states),
                failure,
            }
        } else {
            Registry::Complete(
                inventory
                    .states
                    .into_iter()
                    .map(|(node, codec)| {
                        (
                            node,
                            DeclaredState {
                                schema: codec.portable_schema(),
                                codec,
                            },
                        )
                    })
                    .collect(),
            )
        }));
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
        let empty = match &self.registry.0 {
            Registry::Complete(states) => states.is_empty(),
            Registry::Unknown { states, .. } => states
                .lock()
                .map_err(|_| {
                    RuntimeError::Internal(
                        "logical semantic-state registry is poisoned. Reload this session".into(),
                    )
                })?
                .is_empty(),
        };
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
    /// Check source coverage before compiling any regions. An empty inventory
    /// needs no remapped registry, only a stateless check on the result.
    pub fn child_needs_state_projection(&self, selected: impl Fn(NodeId) -> bool) -> Result<bool> {
        self.ensure_inventory(false)?;
        let states = self.registry.admitted()?;
        if let Some(missing) = states.keys().find(|&&node| !selected(node)) {
            return Err(RuntimeError::UnsupportedExecutionState {
                reason: format!(
                    "child placement omitted mutable node #{}. Preserve source state during selection",
                    missing.0
                ),
            });
        }
        Ok(!states.is_empty())
    }

    /// Bind a prepared, extracted child region before creating any kernels.
    /// A local ID is meaningful only after the session proves its provenance.
    pub(crate) fn project_region(
        &self,
        graph: &Graph,
        provider: &Arc<dyn ExecutionProvider>,
        members: &[NodeId],
        source: &dyn Fn(NodeId, &Graph) -> Result<NodeId>,
    ) -> Result<Arc<Self>> {
        let refusal = |reason: String| RuntimeError::UnsupportedExecutionState { reason };
        if !graph.subgraphs().is_empty() || !self.children.is_empty() {
            return Err(refusal("a nested body cannot be flattened into a state projection. Keep its control-flow owner intact".into()));
        }
        let logical = self.registry.admitted()?;
        let mut local = Inventory::query(graph, graph.opset_imports(), provider.as_ref());
        if let Some((node, error)) = local.failure {
            return Err(RuntimeError::NodeExecutionStateInventory {
                node: NodeExecutionStatePath {
                    graphs: self.path.clone(),
                    node,
                },
                source: Arc::new(error),
            });
        }
        let mut remaining = members
            .iter()
            .filter_map(|id| logical.get(id).map(|state| (*id, state)))
            .collect::<BTreeMap<_, _>>();
        for (&id, codec) in &mut local.states {
            let original = source(id, graph)?;
            let Some(state) = remaining.remove(&original) else {
                return Err(refusal(format!(
                    "region node #{} has no unique logical state at #{}. Preserve mutable node identities during placement",
                    id.0, original.0
                )));
            };
            if !Arc::ptr_eq(&self.provider, provider)
                || state.schema != codec.portable_schema()
                || state.schema != state.codec.portable_schema()
                || codec.as_any().type_id() != state.codec.as_any().type_id()
            {
                return Err(refusal(format!(
                    "logical node #{} changed provider or state codec during extraction. Keep the original state owner",
                    original.0
                )));
            }
            *codec = state.codec.clone();
        }
        if let Some((node, _)) = remaining.first_key_value() {
            return Err(refusal(format!(
                "logical state for node #{} disappeared during region preparation. Preserve every mutable node",
                node.0
            )));
        }
        Ok(Self::build(
            graph,
            graph.opset_imports(),
            provider.clone(),
            Arc::from([]),
            local,
        ))
    }

    pub(crate) fn ensure_inventory(&self, require_empty: bool) -> Result<()> {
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
        let states = self.registry.admitted()?;
        if require_empty && let Some((&node, state)) = states.first_key_value() {
            let path = NodeExecutionStatePath {
                graphs: Arc::clone(&self.path),
                node,
            };
            return Err(RuntimeError::UnsupportedExecutionState {
                reason: format!(
                    "implicit node state at {path} ({}) on '{}' prevents stateless execution; supply explicit state ports or use ordinary execution with codec capture and restore",
                    state.schema,
                    self.provider.name()
                ),
            });
        }
        for child in self.children.values() {
            child.ensure_inventory(require_empty)?;
        }
        Ok(())
    }
    /// Require an empty logical inventory, including unexecuted lexical bodies.
    pub fn require_stateless_inventory(&self) -> Result<()> {
        self.ensure_inventory(true)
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

/// Live codecs can be lent only while the contributing executor is exclusive.
/// Initial codecs are freshly created and cannot mutate live progression.
pub enum RegionStateAccess<'a> {
    Initial(&'a Executor),
    Live(&'a mut Executor),
}

enum Codec<'a> {
    Initial(Box<dyn NodeRunState>),
    Live(&'a dyn NodeRunState),
}

type Remap<'a> = dyn Fn(NodeId, &Graph) -> Result<NodeId> + 'a;

/// Resolve every address and construct every requested codec before lending
/// the first one. No registry lock crosses a visitor or provider call.
#[derive(Default)]
pub struct RegionNodeStates<'a> {
    states: smallvec::SmallVec<(NodeExecutionStatePath, Codec<'a>), 2>,
}

impl<'a> RegionNodeStates<'a> {
    /// Consume the builder on admission. An error discards even the valid
    /// prefix, so it can never be visited as a complete inventory.
    pub fn with_identity(mut self, region: RegionStateAccess<'a>) -> Result<Self> {
        self.add(region, None)?;
        Ok(self)
    }

    pub fn with_mapped(
        mut self,
        region: RegionStateAccess<'a>,
        source: impl Fn(NodeId, &Graph) -> Result<NodeId>,
    ) -> Result<Self> {
        self.add(region, Some(&source))?;
        Ok(self)
    }

    fn add(&mut self, region: RegionStateAccess<'a>, source: Option<&Remap<'_>>) -> Result<()> {
        let (executor, initial): (&'a Executor, _) = match region {
            RegionStateAccess::Initial(exec) => (exec, true),
            RegionStateAccess::Live(exec) => (&*exec, false),
        };
        let Some(scope) = executor.node_state_scope() else {
            return Ok(());
        };
        scope.ensure_inventory(false)?;
        self.collect(scope, executor.graph(), initial, source)
    }

    fn collect(
        &mut self,
        scope: &'a NodeStateScope,
        graph: &Graph,
        initial: bool,
        source: Option<&Remap<'_>>,
    ) -> Result<()> {
        // Only complete declarations pass inventory admission. Use their
        // immutable schema instead of asking mutable codecs during reset.
        for (&local, state) in scope.registry.admitted()? {
            let mut path = NodeExecutionStatePath {
                graphs: Arc::clone(&scope.path),
                node: local,
            };
            let mapped = match source {
                Some(map) => map(local, graph)?,
                None => local,
            };
            if state.codec.portable_schema() != state.schema {
                return Err(RuntimeError::UnsupportedExecutionState {
                    reason: format!(
                        "retained codec for {path} no longer matches '{}'. Reload with a provider preserving logical codec identity",
                        state.schema
                    ),
                });
            }
            let codec = if initial {
                Codec::Initial(scope.initial_codec(graph, &path, state.schema)?)
            } else {
                Codec::Live(state.codec.as_ref())
            };
            path.node = mapped;
            self.states.push((path, codec));
        }

        for (key, child) in &scope.children {
            // Extraction proves root results only. A private body cannot be
            // flattened or guessed from the enclosing operation's address.
            if source.is_some() {
                child.ensure_inventory(true)?;
                continue;
            }
            let body = graph.subgraphs().get(key).ok_or_else(|| {
                RuntimeError::Internal(format!(
                    "logical subgraph node#{}/{} is missing. Preserve source graph provenance",
                    key.0.0, key.1
                ))
            })?;
            self.collect(child, body, initial, None)?;
        }
        Ok(())
    }

    pub fn visit(mut self, visitor: &mut StateVisitor<'_>) -> Result<()> {
        self.states.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for pair in self.states.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(RuntimeError::UnsupportedExecutionState {
                    reason: format!(
                        "multiple region codecs claim {}. Preserve one owner per semantic node",
                        pair[0].0
                    ),
                });
            }
        }
        for (path, codec) in self.states {
            let state = match &codec {
                Codec::Live(state) => *state,
                Codec::Initial(state) => state.as_ref(),
            };
            visitor(&path, state)
                .map_err(|source| RuntimeError::ExecutionStateVisitor { node: path, source })?;
        }
        Ok(())
    }
}
