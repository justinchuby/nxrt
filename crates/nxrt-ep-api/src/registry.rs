//! Op → kernel-factory registry and the EP registry.

use std::collections::HashMap;
#[cfg(feature = "ort-bridge")]
use std::path::Path;

use nxrt_ir::{DataType, Node, Shape};

#[cfg(feature = "ort-bridge")]
use crate::abi::LegacyOrtEp;
use crate::error::Result;
use crate::kernel::{Kernel, WorkspacePlanning};
#[cfg(feature = "ort-bridge")]
use crate::provider::EpConfig;
use crate::provider::{EpId, ExecutionProvider};

/// Provider-local registrations. A returned index is stable for the lifetime
/// of this table. Schema lookup can maintain a secondary revision index.
pub struct KernelTable<T> {
    entries: Vec<T>,
}

impl<T> Default for KernelTable<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

impl<T> KernelTable<T> {
    pub fn register(&mut self, entry: T) -> usize {
        let index = self.entries.len();
        self.entries.push(entry);
        index
    }

    pub fn entries(&self) -> &[T] {
        &self.entries
    }

    pub fn select(&self, accepts: impl FnMut(&T) -> bool) -> Option<KernelChoice<'_, T>> {
        select_kernel(self.entries(), accepts)
    }
}

/// A choice borrows the exact implementation whose admission succeeded.
/// Keep construction fallible and outside the probe. Errors after selection
/// must propagate instead of retrying a different numerical policy.
#[derive(Debug)]
pub struct KernelChoice<'a, T> {
    pub index: usize,
    pub implementation: &'a T,
}

/// Static tables and dynamically registered implementations share the
/// provider's priority order. Resolve the schema revision first. Ineligible
/// implementations do not acquire resources or publish diagnostics.
pub fn select_kernel<T>(
    entries: &[T],
    mut accepts: impl FnMut(&T) -> bool,
) -> Option<KernelChoice<'_, T>> {
    let Ok(choice) = try_select_kernel(entries, |entry| {
        Ok::<_, std::convert::Infallible>(accepts(entry))
    });
    choice
}

/// Ordered alternatives whose admission constructs the lowering itself.
/// Only a clean decline advances. Use a Result payload for terminal errors.
pub fn probe_kernel<T, R>(implementations: &[T], probe: impl FnMut(&T) -> Option<R>) -> Option<R> {
    implementations.iter().find_map(probe)
}

/// A failed device query must not look like an unsupported implementation.
pub fn try_select_kernel<T, E>(
    entries: &[T],
    mut accepts: impl FnMut(&T) -> std::result::Result<bool, E>,
) -> std::result::Result<Option<KernelChoice<'_, T>>, E> {
    for (index, implementation) in entries.iter().enumerate() {
        if accepts(implementation)? {
            return Ok(Some(KernelChoice {
                index,
                implementation,
            }));
        }
    }
    Ok(None)
}

#[test]
fn implementation_priority_is_local_and_declines_do_not_claim() {
    let mut table = KernelTable::default();
    table.register(8);
    table.register(4);
    assert_eq!(table.select(|&width| width <= 8).unwrap().index, 0);
    assert_eq!(
        *table.select(|&width| width <= 6).unwrap().implementation,
        4
    );
    assert!(table.select(|&width| width <= 2).is_none());
    assert_eq!(
        try_select_kernel(table.entries(), |&w| if w == 8 {
            Err("probe")
        } else {
            Ok(true)
        })
        .unwrap_err(),
        "probe"
    );
}

/// A family binds its registrations to one decoded operator and its own
/// device facts. Decoding precedes the capability probes and happens once.
pub trait KernelSpec {
    type Op<'g>: nxrt_ir::operator::Operator<'g>;
    type Context: ?Sized;

    /// Requirements shared by this family on every present input and output.
    /// The registry checks these on the proposed node before decoding once.
    /// Keep per-slot requirements and device-specific choices in `admits`.
    /// An empty list only requires live value IDs.
    const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] = &[];

    fn admits(&self, op: &Self::Op<'_>, context: &Self::Context) -> bool;
}

pub struct SelectedKernel<'k, 'g, T: KernelSpec> {
    pub implementation: &'k T,
    pub op: T::Op<'g>,
}

pub fn select_typed<'k, 'g, T: KernelSpec>(
    entries: &'k [T],
    graph: &'g nxrt_ir::Graph,
    id: nxrt_ir::NodeId,
    context: &T::Context,
) -> Option<SelectedKernel<'k, 'g, T>> {
    select_typed_node(entries, graph, graph.try_node(id)?, context)
}

/// Evaluate the actual proposed replacement before it enters the arena.
/// Its provisional ID can still name a different source operator. Schemas
/// requiring graph-owned attributes may reject detached proposals.
pub fn select_typed_node<'k, 'g, T: KernelSpec>(
    entries: &'k [T],
    graph: &'g nxrt_ir::Graph,
    node: &'g nxrt_ir::Node,
    context: &T::Context,
) -> Option<SelectedKernel<'k, 'g, T>> {
    use nxrt_ir::operator::Operator;
    // A detached candidate can reuse an anchor ID, but its value ports must
    // already belong to the graph before any schema consults tensor facts.
    if node.input_values().chain(node.output_values()).any(|id| {
        graph
            .try_value(id)
            .is_none_or(|v| !T::PORT_LAYOUT.iter().all(|c| c.accepts_value(v)))
    }) {
        return None;
    }
    let op = T::Op::decode(graph, node)?;
    let selected = select_kernel(entries, |k| k.admits(&op, context))?;
    Some(SelectedKernel {
        implementation: selected.implementation,
        op,
    })
}

/// Single implementation for an owned schema that already validates its
/// types and geometry. Require row-major logical ports on the actual call.
/// Physical binding and device constraints remain the provider's responsibility.
pub fn select_contiguous_node<O: for<'g> nxrt_ir::operator::Operator<'g>>(
    graph: &nxrt_ir::Graph,
    node: &nxrt_ir::Node,
) -> Option<O> {
    struct Contiguous<O>(std::marker::PhantomData<O>);
    impl<O: for<'g> nxrt_ir::operator::Operator<'g>> KernelSpec for Contiguous<O> {
        type Op<'g> = O;
        type Context = ();
        const PORT_LAYOUT: &'static [nxrt_ir::LayoutConstraint] =
            &[nxrt_ir::LayoutConstraint::Contiguous];
        fn admits(&self, _: &O, _: &()) -> bool {
            true
        }
    }
    let entries = [Contiguous(std::marker::PhantomData::<O>)];
    select_typed_node(&entries, graph, node, &()).map(|choice| choice.op)
}

impl<T: KernelSpec> KernelTable<T> {
    pub fn resolve<'k, 'g>(
        &'k self,
        graph: &'g nxrt_ir::Graph,
        id: nxrt_ir::NodeId,
        context: &T::Context,
    ) -> Option<SelectedKernel<'k, 'g, T>> {
        select_typed(self.entries(), graph, id, context)
    }
}

/// Registry key: an operator identity plus the opset version it was introduced.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct OpKey {
    pub op_type: String,
    pub domain: String,
    pub since_version: u64,
}

impl OpKey {
    pub fn new(op_type: impl Into<String>, domain: impl Into<String>, since_version: u64) -> Self {
        Self {
            op_type: op_type.into(),
            domain: domain.into(),
            since_version,
        }
    }
}

/// Normalise the default ONNX domain: the empty string and `"ai.onnx"` name the
/// same (standard) domain. Contrib domains (e.g. `"com.microsoft"`) are left
/// untouched. Keeps dispatch keyed on `(op_type, domain)` model-agnostically.
fn norm_domain(domain: &str) -> &str {
    if domain == "ai.onnx" { "" } else { domain }
}

/// Retained cold compilation context for independently compiled expert programs.
/// Uses the existing executor scope and resource owners; creates no new domain.
pub struct ExpertProgramContext {
    pub scope: crate::GraphKernelScope,
    pub resources: Option<std::sync::Arc<crate::resources::ExecutionResources>>,
}

/// A selected factory's independently placeable expert program. Provider
/// orchestration sees only a complete tensor graph; source arithmetic, bindings,
/// routing and final publication stay with the factory that proved them.
pub trait ExpertProgramBuilder: Send {
    fn graph(&self) -> &nxrt_ir::Graph;
    fn experts(&self) -> usize;
    /// `body` was compiled by `target`. Retain the provider through any saved
    /// workspace context reader and prepare target scratch in that context.
    fn finish(
        self: Box<Self>,
        body: Box<dyn Kernel>,
        target: std::sync::Arc<dyn crate::ExecutionProvider>,
        eligible_experts: &[usize],
        placement: crate::ExpertPlacementPolicy,
        context: ExpertProgramContext,
    ) -> Result<Box<dyn Kernel>>;
}

/// Creates kernels for a specific op.
pub trait KernelFactory: Send + Sync {
    /// Structural work for this factory's already-lowered Host kernel.
    /// Return `None` unless the supplied geometry identifies the work
    /// without constructing a kernel or accessing initializer payloads.
    fn lowered_host_work(
        &self,
        _graph: &nxrt_ir::Graph,
        _node: &Node,
    ) -> Option<crate::KernelStructure> {
        None
    }

    /// Cold source geometry only. The caller separately validates immutable
    /// initializer ownership/backing; this does not enable paging or compile a body.
    fn expert_bank_metadata(
        &self,
        _graph: &nxrt_ir::Graph,
        _node: &Node,
    ) -> Result<Vec<crate::ExpertBankMetadata>> {
        Ok(Vec::new())
    }

    /// Cold metadata-only capability. No source weight materialization, target
    /// compilation or resource admission occurs during discovery.
    fn expert_program(
        &self,
        _graph: &nxrt_ir::Graph,
        _node: &Node,
    ) -> Result<Option<Box<dyn ExpertProgramBuilder>>> {
        Ok(None)
    }

    /// Immutable input delivery contract. The selected versioned factory must
    /// advertise host mapping only for slots its kernel can read on the CPU.
    /// This query performs no preparation, grants, or payload allocation.
    fn weight_delivery(&self, _node: &Node) -> crate::NodeWeightDelivery {
        crate::NodeWeightDelivery::Resident
    }

    /// A structural capability rejection from immutable node metadata.
    ///
    /// Registries query the selected versioned factory before partitioning.
    /// Return None when no additional restriction is known from the supplied
    /// metadata. Input dimensions may be symbolic, and metadata arrays may be
    /// incomplete; empty claim shapes can also represent unknown rank under
    /// the current IR contract. Keep this query free of kernel preparation, device work,
    /// thread-pool initialization and memory grants; never decline on timing.
    /// Factory creation must retain its final validation for concrete shapes.
    fn unsupported_reason(
        &self,
        _node: &Node,
        _opset: u64,
        _input_shapes: &[Shape],
        _input_dtypes: &[DataType],
    ) -> Option<String> {
        None
    }

    /// Prepare immutable initializer state without constructing a runtime kernel.
    /// The provider selects this versioned factory using the graph's effective
    /// opset. Missing host bytes do not imply a mutable input. Keep all existing
    /// retention, memory-admission and owner-lifetime policy in this factory's
    /// implementation; the default creates no state and obtains no grants.
    fn prepare_static_constants(
        &self,
        _node: &Node,
        _constant_inputs: &[bool],
        _constants: &[Option<crate::KernelConstantInput<'_>>],
    ) -> Result<Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>> {
        Ok(None)
    }

    /// Construct the complete mutable semantic node owner before shape
    /// specialization. `None` certifies that this factory owns no semantic
    /// execution state: immutable derived caches and disposable workspace do
    /// not affect numerical continuation. A stateful factory must override
    /// this and bind the same type through `Kernel::bind_node_run_state`.
    /// The caller owns admission and must retain this owner across variants.
    fn create_node_run_state(&self, _node: &Node) -> Result<Option<Box<dyn crate::NodeRunState>>> {
        Ok(None)
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>>;
}

/// Positional contract for a single wire revision. Ranges describe a
/// required prefix followed by optional slots. A custom check can express
/// interleaved holes, repeated groups or dependencies between outputs.
pub struct CallSignature {
    min_slots: usize,
    inputs: std::ops::RangeInclusive<usize>,
    outputs: std::ops::RangeInclusive<usize>,
    check: fn(&Node) -> bool,
}

impl CallSignature {
    pub const fn new(
        inputs: std::ops::RangeInclusive<usize>,
        outputs: std::ops::RangeInclusive<usize>,
    ) -> Self {
        Self {
            min_slots: *inputs.start(),
            inputs,
            outputs,
            check: |_| true,
        }
    }

    /// A required input after an optional hole increases the minimum
    /// serialized length without making the intervening operands required.
    pub const fn min_input_slots(mut self, count: usize) -> Self {
        assert!(count >= *self.inputs.start() && count <= *self.inputs.end());
        self.min_slots = count;
        self
    }

    pub const fn checked(mut self, check: fn(&Node) -> bool) -> Self {
        self.check = check;
        self
    }

    fn admits(&self, node: &Node, revision: u64) -> bool {
        fn valid<T>(slots: &[Option<T>], range: &std::ops::RangeInclusive<usize>) -> bool {
            range.contains(&slots.len()) && slots[..*range.start()].iter().all(Option::is_some)
        }
        node.overload.is_empty()
            && node
                .version
                .is_none_or(|v| u64::try_from(v) == Ok(revision))
            && node.inputs().len() >= self.min_slots
            && valid(node.inputs(), &self.inputs)
            && valid(node.outputs(), &self.outputs)
            && (self.check)(node)
    }
}

/// Visibility is independent of the version and port contract.
#[derive(Clone, Copy)]
pub enum Exposure {
    Native,
    PluginAndNative,
}

struct Registration {
    signature: Option<CallSignature>,
    key: OpKey,
    end_version: u64,
    native_only: bool,
    planning: WorkspacePlanning,
    factory: Box<dyn KernelFactory>,
}

/// Maps `(op_type, domain, opset)` → kernel factory.
#[derive(Default)]
pub struct OpRegistry {
    factories: KernelTable<Registration>,
    /// Normalized domain → op type → entry indices sorted by since_version.
    /// Probing a node borrows both names without constructing an owned key.
    by_op: HashMap<String, HashMap<String, Vec<usize>>>,
}

impl OpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Retain only the effective factory at a provider's compiled domain
    /// revision. Resolve before consuming entries so an expired newer
    /// registration never exposes a shadowed older implementation.
    pub fn into_domain_revision(self, domain: &str, revision: u64) -> Self {
        let domain = norm_domain(domain);
        let mut selected = vec![false; self.factories.entries().len()];
        if let Some(ops) = self.by_op.get(domain) {
            for revisions in ops.values() {
                let end = revisions
                    .partition_point(|&i| self.factories.entries[i].key.since_version <= revision);
                if let Some(&i) = revisions[..end].last() {
                    selected[i] = revision <= self.factories.entries[i].end_version;
                }
            }
        }
        let mut result = Self::new();
        for (mut entry, keep) in self.factories.entries.into_iter().zip(selected) {
            if entry.key.domain == domain {
                if !keep {
                    continue;
                }
                entry.key.since_version = revision;
                entry.end_version = revision;
            }
            result.insert(entry);
        }
        result
    }

    /// Register a factory under `key`.
    pub fn register(
        &mut self,
        key: OpKey,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        self.register_through(key, u64::MAX, planning, factory);
    }

    /// Register a native-only schema revision that must not be advertised
    /// through the shipped ORT kernel-registry ABI.
    pub fn register_native_only(
        &mut self,
        key: OpKey,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        self.insert(Registration {
            signature: None,
            key,
            end_version: u64::MAX,
            native_only: true,
            planning,
            factory,
        });
    }

    /// Register a schema revision with an explicit inclusive upper opset bound.
    pub fn register_through(
        &mut self,
        key: OpKey,
        end_version: u64,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        self.insert(Registration {
            signature: None,
            key,
            end_version,
            native_only: false,
            planning,
            factory,
        });
    }

    /// Bind one exact schema to the original factory. No wrapping or
    /// forwarding of provider-specific planning and weight hooks is needed.
    pub fn register_exact(
        &mut self,
        key: OpKey,
        signature: CallSignature,
        exposure: Exposure,
        planning: WorkspacePlanning,
        factory: Box<dyn KernelFactory>,
    ) {
        self.insert(Registration {
            end_version: key.since_version,
            key,
            signature: Some(signature),
            native_only: matches!(exposure, Exposure::Native),
            planning,
            factory,
        });
    }

    /// Explain a declined exact registration without constructing a kernel.
    /// Call this on the cold path after lookup_node returns None.
    pub fn call_mismatch(&self, node: &Node, opset: u64) -> Option<String> {
        let entry = self.lookup_entry(&node.op_type, node.domain(), opset)?;
        let signature = entry.signature.as_ref()?;
        if signature.admits(node, opset) {
            return None;
        }
        let name = format!("{}::{} at opset {opset}", node.domain(), node.op_type);
        let count = node.inputs().len();
        let min = signature.min_slots;
        let max = *signature.inputs.end();
        Some(if !(min..=max).contains(&count) {
            format!("{name} expected {min} to {max} positional inputs, got {count}")
        } else if !node.overload.is_empty()
            || node.version.is_some_and(|v| u64::try_from(v) != Ok(opset))
        {
            format!(
                "{name} requires the default overload and matching local revision, got {:?} and {:?}",
                node.overload, node.version
            )
        } else {
            format!(
                "{name} has invalid positional slots ({count} inputs, {} outputs). Check required operands and paired outputs",
                node.outputs().len()
            )
        })
    }

    /// Select an executable call. Use name-only lookup for catalog queries.
    pub fn lookup_node(&self, node: &Node, opset: u64) -> Option<&dyn KernelFactory> {
        let entry = self.lookup_entry(&node.op_type, node.domain(), opset)?;
        if let Some(signature) = &entry.signature
            && !signature.admits(node, opset)
        {
            return None;
        }
        Some(entry.factory.as_ref())
    }

    fn insert(&mut self, mut entry: Registration) {
        let key = &mut entry.key;
        key.domain = norm_domain(&key.domain).to_owned();
        let revisions = self
            .by_op
            .entry(key.domain.clone())
            .or_default()
            .entry(key.op_type.clone())
            .or_default();
        match revisions.binary_search_by_key(&key.since_version, |&idx| {
            self.factories.entries[idx].key.since_version
        }) {
            Ok(pos) => {
                let previous = &mut self.factories.entries[revisions[pos]];
                // A factory replacement cannot opt an excluded schema into the plugin ABI.
                entry.native_only |= previous.native_only;
                *previous = entry;
            }
            Err(pos) => {
                revisions.insert(pos, self.factories.register(entry));
            }
        }
    }

    /// Look up the best matching factory: the highest `since_version` that is
    /// `<= opset` for the given `(op_type, domain)`.
    pub fn lookup(&self, op_type: &str, domain: &str, opset: u64) -> Option<&dyn KernelFactory> {
        self.lookup_entry(op_type, domain, opset)
            .map(|entry| entry.factory.as_ref())
    }

    /// Capability of the exact versioned registration selected for compilation.
    pub fn workspace_planning(
        &self,
        op_type: &str,
        domain: &str,
        opset: u64,
    ) -> Option<WorkspacePlanning> {
        self.lookup_entry(op_type, domain, opset)
            .map(|entry| entry.planning)
    }

    fn lookup_entry(&self, op_type: &str, domain: &str, opset: u64) -> Option<&Registration> {
        let revisions = self.by_op.get(norm_domain(domain))?.get(op_type)?;
        let end = revisions
            .partition_point(|&idx| self.factories.entries[idx].key.since_version <= opset);
        let entry = &self.factories.entries[revisions[end.checked_sub(1)?]];
        (opset <= entry.end_version).then_some(entry)
    }

    /// Whether a factory covers this opset.
    pub fn supports(&self, op_type: &str, domain: &str, opset: u64) -> bool {
        self.lookup_entry(op_type, domain, opset).is_some()
    }

    /// Inclusive explicit upper bound for a normalized registration key.
    pub fn explicit_end_version(&self, key: &OpKey) -> u64 {
        self.by_op
            .get(&key.domain)
            .and_then(|ops| ops.get(&key.op_type))
            .and_then(|revisions| {
                let pos = revisions
                    .binary_search_by_key(&key.since_version, |&idx| {
                        self.factories.entries[idx].key.since_version
                    })
                    .ok()?;
                Some(self.factories.entries[revisions[pos]].end_version)
            })
            .unwrap_or(u64::MAX)
    }

    /// Earliest registered opset for `(op_type, domain)`, if the EP knows the
    /// operator at any version. Used only to make decline diagnostics actionable.
    pub fn earliest_since_version(&self, op_type: &str, domain: &str) -> Option<u64> {
        let domain = norm_domain(domain);
        let &first = self.by_op.get(domain)?.get(op_type)?.first()?;
        Some(self.factories.entries[first].key.since_version)
    }

    /// Iterate over every registered key `(op_type, domain, since_version)`.
    ///
    /// Domains are already normalized (`"ai.onnx"` collapsed to `""`) at
    /// registration time, so the returned keys carry the exact domain a plugin
    /// EP should advertise to ORT. Used to derive kernel-registry entries from
    /// the real registry rather than a hand-maintained parallel list.
    pub fn keys(&self) -> impl Iterator<Item = &OpKey> {
        self.factories.entries().iter().map(|entry| &entry.key)
    }

    /// Registrations eligible for the shipped ORT plugin ABI.
    pub fn plugin_keys(&self) -> impl Iterator<Item = &OpKey> {
        self.factories
            .entries()
            .iter()
            .filter(|entry| !entry.native_only)
            .map(|entry| &entry.key)
    }

    /// Number of registered entries.
    pub fn len(&self) -> usize {
        self.factories.entries().len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.factories.entries().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provisional_node_ids_are_allowed_but_dangling_ports_are_not() {
        use nxrt_ir::{Graph, ValueId};
        nxrt_ir::define_operator!(Pair, "test", "Pair", 1,
            inputs [x], optional [bias], outputs [y], optional [], attributes []);
        struct Backend;
        impl KernelSpec for Backend {
            type Op<'g> = Pair;
            type Context = ();
            fn admits(&self, _: &Pair, _: &()) -> bool {
                true
            }
        }
        let mut g = Graph::new();
        let x = g.create_value(DataType::Float32, nxrt_ir::static_shape([2]));
        let y = g.create_value(DataType::Float32, nxrt_ir::static_shape([2]));
        let candidate = Pair { x, bias: None, y };
        let accepts =
            |call: Pair| select_typed_node(&[Backend], &g, &call.into_node(), &()).is_some();
        assert!(accepts(candidate));
        let mut candidate_with_hole = candidate.into_node();
        assert_eq!(
            select_contiguous_node::<Pair>(&g, &candidate_with_hole),
            Some(candidate)
        );
        let mut views = g.clone();
        views
            .value_mut(x)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![1]));
        assert!(select_contiguous_node::<Pair>(&views, &candidate_with_hole).is_some());
        views
            .value_mut(y)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![2]));
        assert!(select_contiguous_node::<Pair>(&views, &candidate_with_hole).is_none());
        views
            .value_mut(y)
            .set_layout(nxrt_ir::TensorLayout::contiguous());
        let bias = views.create_value(DataType::Float32, nxrt_ir::static_shape([2]));
        views
            .value_mut(bias)
            .set_layout(nxrt_ir::TensorLayout::strided(vec![0]));
        candidate_with_hole.set_inputs(vec![Some(x), Some(bias)]);
        assert!(select_contiguous_node::<Pair>(&views, &candidate_with_hole).is_none());
        let missing = ValueId(u32::MAX);
        assert!(!accepts(Pair {
            x: missing,
            ..candidate
        }));
        assert!(!accepts(Pair {
            bias: Some(missing),
            ..candidate
        }));
        assert!(!accepts(Pair {
            y: missing,
            ..candidate
        }));
    }

    #[test]
    fn common_layout_precedes_decode_and_variant_probes() {
        use nxrt_ir::{Graph, LayoutConstraint, NodeId, TensorLayout};
        use std::cell::Cell;
        use std::num::NonZeroUsize;
        thread_local! {static DECODES: Cell<usize> = const {Cell::new(0)};}
        struct Call;
        impl nxrt_ir::operator::Operator<'_> for Call {
            fn decode(_: &Graph, _: &Node) -> Option<Self> {
                DECODES.with(|n| n.set(n.get() + 1));
                Some(Self)
            }
        }
        struct Variant(u8);
        impl KernelSpec for Variant {
            type Op<'g> = Call;
            type Context = Cell<u8>;
            const PORT_LAYOUT: &'static [LayoutConstraint] = &[
                LayoutConstraint::Contiguous,
                LayoutConstraint::Aligned(NonZeroUsize::new(16).unwrap()),
            ];
            fn admits(&self, _: &Call, count: &Cell<u8>) -> bool {
                count.set(count.get() + 1);
                self.0 == 1
            }
        }
        let mut g = Graph::new();
        let [x, b, y] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, nxrt_ir::static_shape([2])));
        let id = g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![y]));
        // This provisional call has a bias absent from the installed node.
        let proposal = Node::new(id, "Candidate", vec![Some(x), None, Some(b)], vec![y]);
        let variants = [Variant(0), Variant(1), Variant(2)];
        let probes = Cell::new(0);
        for port in [x, b, y] {
            for layout in [
                TensorLayout::strided(vec![2]),
                TensorLayout {
                    alignment: 8,
                    ..Default::default()
                },
            ] {
                g.value_mut(port).set_layout(layout);
                assert!(select_typed_node(&variants, &g, &proposal, &probes).is_none());
            }
            g.value_mut(port).set_layout(TensorLayout::strided(vec![1]));
        }
        assert_eq!(DECODES.with(Cell::get), 0);
        assert_eq!(probes.get(), 0);
        let chosen = select_typed_node(&variants, &g, &proposal, &probes).unwrap();
        assert_eq!(chosen.implementation.0, 1);
        assert_eq!(DECODES.with(Cell::get), 1);
        assert_eq!(probes.get(), 2);
    }

    struct DummyFactory(u64);

    impl KernelFactory for DummyFactory {
        fn create(&self, _node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
            let _ = self.0;
            unreachable!("registry tests do not create kernels")
        }
    }

    #[test]
    fn domain_revision_keeps_only_selected_factories_and_respects_expiry() {
        let mut reg = OpRegistry::new();
        for op in ["Active", "Expired"] {
            reg.register(
                OpKey::new(op, "", 1),
                WorkspacePlanning::None,
                Box::new(DummyFactory(1)),
            );
        }
        reg.register_through(
            OpKey::new("Expired", "ai.onnx", 13),
            28,
            WorkspacePlanning::None,
            Box::new(DummyFactory(2)),
        );
        reg.register(
            OpKey::new("Active", "custom", 1),
            WorkspacePlanning::None,
            Box::new(DummyFactory(3)),
        );
        let current = reg.into_domain_revision("ai.onnx", 29);
        assert_eq!(current.len(), 2);
        assert!(current.supports("Active", "custom", 1));
        for domain in ["", "ai.onnx"] {
            assert!(current.supports("Active", domain, 29));
            assert!(!current.supports("Expired", domain, 29));
            assert!(!current.supports("Active", domain, 28));
            assert!(!current.supports("Active", domain, 30));
        }
    }

    #[test]
    fn indexed_queries_match_linear_reference() {
        let mut registry = OpRegistry::new();
        let mut state = 0x9e37_79b9_u64;
        let ops = ["Add", "Mul", "Gemm", "Attention"];
        let domains = ["", "ai.onnx", "com.microsoft", "pkg.nxrt._private"];

        for factory_id in 0..256 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let op_type = ops[(state as usize) % ops.len()];
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let domain = domains[(state as usize) % domains.len()];
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let since_version = state % 25;
            registry.register(
                OpKey::new(op_type, domain, since_version),
                WorkspacePlanning::None,
                Box::new(DummyFactory(factory_id)),
            );
        }

        for _ in 0..512 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let op_type = ops[(state as usize) % ops.len()];
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let domain = domains[(state as usize) % domains.len()];
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let opset = state % 30;
            let domain = norm_domain(domain);

            let linear_lookup = registry
                .factories
                .entries()
                .iter()
                .filter(|entry| {
                    let key = &entry.key;
                    key.op_type == op_type && key.domain == domain && key.since_version <= opset
                })
                .max_by_key(|entry| entry.key.since_version)
                .map(|entry| entry.factory.as_ref());
            match (registry.lookup(op_type, domain, opset), linear_lookup) {
                (Some(indexed), Some(linear)) => assert!(std::ptr::eq(indexed, linear)),
                (None, None) => {}
                _ => panic!("indexed lookup differed from linear reference"),
            }

            let linear_supports = registry.keys().any(|key| {
                key.op_type == op_type && key.domain == domain && key.since_version <= opset
            });
            assert_eq!(registry.supports(op_type, domain, opset), linear_supports);

            let linear_earliest = registry
                .keys()
                .filter(|key| key.op_type == op_type && key.domain == domain)
                .map(|key| key.since_version)
                .min();
            assert_eq!(
                registry.earliest_since_version(op_type, domain),
                linear_earliest
            );
        }
    }

    #[test]
    fn schema_resolution_selects_latest_registered_since_version() {
        let mut registry = OpRegistry::new();
        registry.register(
            OpKey::new("DsaIndexSelect", "pkg.nxrt._private", 1),
            WorkspacePlanning::None,
            Box::new(DummyFactory(1)),
        );
        registry.register(
            OpKey::new("DsaIndexSelect", "pkg.nxrt._private", 3),
            WorkspacePlanning::Metadata,
            Box::new(DummyFactory(3)),
        );

        let resolved_v1 = registry
            .lookup("DsaIndexSelect", "pkg.nxrt._private", 1)
            .expect("opset 1 resolves schema v1");
        let resolved_v2 = registry
            .lookup("DsaIndexSelect", "pkg.nxrt._private", 2)
            .expect("opset 2 still resolves schema v1");
        let resolved_v3 = registry
            .lookup("DsaIndexSelect", "pkg.nxrt._private", 3)
            .expect("opset 3 resolves the newly registered schema");
        let resolved_v4 = registry
            .lookup("DsaIndexSelect", "pkg.nxrt._private", 4)
            .expect("opset 4 keeps using the newest schema");

        assert!(std::ptr::eq(resolved_v1, resolved_v2));
        assert!(!std::ptr::eq(resolved_v1, resolved_v3));
        assert!(std::ptr::eq(resolved_v3, resolved_v4));
        assert!(
            registry
                .lookup("DsaIndexSelect", "pkg.nxrt._private", 0)
                .is_none()
        );
        assert_eq!(
            registry.workspace_planning("DsaIndexSelect", "pkg.nxrt._private", 0),
            None
        );
        assert_eq!(
            registry.workspace_planning("DsaIndexSelect", "pkg.nxrt._private", 2),
            Some(WorkspacePlanning::None)
        );
        assert_eq!(
            registry.workspace_planning("DsaIndexSelect", "pkg.nxrt._private", 3),
            Some(WorkspacePlanning::Metadata)
        );
    }

    #[test]
    fn replacing_a_revision_preserves_visibility_and_respects_gaps() {
        let mut registry = OpRegistry::new();
        let key = OpKey::new("Add", "", 7);
        registry.register_native_only(
            key.clone(),
            WorkspacePlanning::None,
            Box::new(DummyFactory(1)),
        );
        for v in [12, 1] {
            registry.register(
                OpKey::new("Add", "", v),
                WorkspacePlanning::None,
                Box::new(DummyFactory(v)),
            );
        }
        registry.register_through(
            OpKey::new("Add", "ai.onnx", 7),
            9,
            WorkspacePlanning::Metadata,
            Box::new(DummyFactory(2)),
        );
        assert_eq!(registry.len(), 3);
        assert_eq!(registry.explicit_end_version(&key), 9);
        assert_eq!(
            registry.workspace_planning("Add", "ai.onnx", 9),
            Some(WorkspacePlanning::Metadata)
        );
        assert!(!registry.supports("Add", "", 10));
        assert!(registry.supports("Add", "", 12));
        registry.register(
            key.clone(),
            WorkspacePlanning::None,
            Box::new(DummyFactory(3)),
        );
        assert_eq!(registry.explicit_end_version(&key), u64::MAX);
        assert!(registry.supports("Add", "ai.onnx", 10));
        assert_eq!(registry.plugin_keys().count(), 2);
        assert!(!registry.plugin_keys().any(|k| k == &key));
    }

    #[test]
    fn native_only_revisions_dispatch_without_entering_plugin_advertisement() {
        let mut registry = OpRegistry::new();
        registry.register(
            OpKey::new("Cast", "ai.onnx", 1),
            WorkspacePlanning::None,
            Box::new(DummyFactory(1)),
        );
        registry.register_native_only(
            OpKey::new("Cast", "ai.onnx", 21),
            WorkspacePlanning::None,
            Box::new(DummyFactory(21)),
        );

        assert!(registry.supports("Cast", "", 21));
        assert_eq!(
            registry
                .keys()
                .map(|key| key.since_version)
                .collect::<std::collections::BTreeSet<_>>(),
            [1, 21].into_iter().collect()
        );
        assert_eq!(
            registry
                .plugin_keys()
                .map(|key| key.since_version)
                .collect::<Vec<_>>(),
            vec![1]
        );
    }
}

/// Ordered set of execution providers. Use the providers in priority
/// order for source region discovery. A kernel lookup cannot authorize
/// graph placement on a provider that requires a closed region.
#[derive(Default)]
pub struct EpRegistry {
    eps: Vec<Box<dyn ExecutionProvider>>,
    /// Priority order as indices into `eps` (front = highest priority).
    priority: Vec<EpId>,
}

impl EpRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an EP, returning its [`EpId`]. Appended to the priority list.
    pub fn register(&mut self, ep: Box<dyn ExecutionProvider>) -> EpId {
        let id = EpId(self.eps.len() as u32);
        self.eps.push(ep);
        self.priority.push(id);
        id
    }

    /// Load a legacy ORT plugin EP from a shared library.
    ///
    /// The loaded provider remains in this registry (and keeps its dynamic
    /// library handle alive). Legacy EPs negotiate graph-level subgraphs through
    /// [`crate::abi::PluginExecutionPlan`], rather than claiming individual nodes.
    #[cfg(feature = "ort-bridge")]
    pub fn load_legacy(&mut self, path: &Path, config: &EpConfig) -> Result<EpId> {
        Ok(self.register(Box::new(LegacyOrtEp::load(path, config)?)))
    }

    /// Override the priority order.
    pub fn set_priority(&mut self, order: Vec<EpId>) {
        self.priority = order;
    }

    /// Borrow an EP by id.
    pub fn get(&self, id: EpId) -> Option<&dyn ExecutionProvider> {
        self.eps.get(id.0 as usize).map(|b| b.as_ref())
    }

    /// The priority order.
    pub fn priority(&self) -> &[EpId] {
        &self.priority
    }
}

#[cfg(all(test, target_os = "linux", feature = "ort-bridge"))]
mod legacy_loader_tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use super::*;

    fn build_fixture(name: &str) -> PathBuf {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = manifest.join("tests/fixtures").join(format!("{name}.c"));
        let output_dir = manifest.join("target/legacy-plugin-fixtures");
        std::fs::create_dir_all(&output_dir).expect("create fixture output directory");
        let output = output_dir.join(format!("lib{name}.so"));
        let status = Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&source)
            .args(["-o"])
            .arg(&output)
            .status()
            .expect("invoke C compiler for legacy plugin fixture");
        assert!(status.success(), "compile legacy plugin fixture");
        output
    }

    #[test]
    fn load_legacy_resolves_and_invokes_plugin_factory() {
        let path = build_fixture("legacy_plugin_stub");
        let mut registry = EpRegistry::new();
        let mut config = EpConfig::default();
        config.options.insert(
            "legacy.registration_name".into(),
            "synthetic-registration".into(),
        );

        let id = registry.load_legacy(&path, &config).expect("load plugin");

        assert_eq!(id, EpId(0));
        assert_eq!(
            registry.get(id).map(ExecutionProvider::name),
            Some("synthetic_legacy_ep")
        );
    }

    #[test]
    fn load_legacy_reports_missing_factory_symbol() {
        let path = build_fixture("missing_create_ep_factories");
        let error = EpRegistry::new()
            .load_legacy(&path, &EpConfig::default())
            .expect_err("missing CreateEpFactories must fail cleanly");

        assert!(matches!(
            error,
            crate::EpError::EpLoadFailed { ref reason, .. }
                if reason.contains("CreateEpFactories symbol was not found")
        ));
    }

    #[test]
    fn load_legacy_rejects_an_incompatible_plugin_abi() {
        let path = build_fixture("incompatible_api_plugin");
        let error = EpRegistry::new()
            .load_legacy(&path, &EpConfig::default())
            .expect_err("newer plugin ABI must fail cleanly");

        assert!(matches!(
            error,
            crate::EpError::EpLoadFailed { ref reason, .. }
                if reason.contains("requires ORT API version")
        ));
    }
}
