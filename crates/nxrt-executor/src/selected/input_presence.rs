//! One run's canonical host inputs, reusing storage sized by supplied inputs.
use super::*;

/// Named arguments for one invocation, independent of any separately bound
/// state or outputs. The input plan retains positions, never borrowed pointers.
#[derive(Clone, Copy)]
pub enum RegionInputs<'a> {
    /// Ordinary tensor inputs, including managed strings.
    Tensors(&'a [(&'a str, &'a Tensor)]),
    /// Contiguous Host views with ordinary staging and upload semantics.
    Host(&'a [(&'a str, crate::HostTensorRef<'a>)]),
    /// Lend eligible views directly to synchronous Host regions. Unaligned
    /// views and inputs that also escape as outputs use owned staging.
    ScopedHost(&'a [(&'a str, crate::HostTensorRef<'a>)]),
}

impl RegionInputs<'_> {
    /// Name the caller's tensor entry point in output admission errors.
    pub fn operation(self) -> &'static str {
        match self {
            Self::Tensors(_) => "run",
            Self::Host(_) => "run_host_inputs",
            Self::ScopedHost(_) => "run_scoped_host_inputs",
        }
    }
}

/// A region may combine a borrowed caller input with a managed string tensor
/// produced by an earlier region. Neither reference may outlive this run.
#[derive(Clone, Copy)]
pub enum RegionFeed<'a> {
    Tensor(&'a Tensor),
    Host(&'a crate::HostTensorRef<'a>),
}

impl<'a> RegionFeed<'a> {
    /// Borrow the logical bytes only, keeping the caller's lifetime.
    pub fn host_bytes(self) -> nxrt_tensor::Result<&'a [u8]> {
        match self {
            Self::Tensor(t) => t.try_as_host_bytes(),
            Self::Host(t) => Ok(t.try_as_bytes()?),
        }
    }
}

impl RunInput for RegionFeed<'_> {
    fn dtype(&self) -> DataType {
        match self {
            Self::Tensor(t) => t.dtype,
            Self::Host(t) => t.dtype(),
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Tensor(t) => &t.shape,
            Self::Host(t) => t.shape(),
        }
    }

    fn is_contiguous(&self) -> bool {
        match self {
            Self::Tensor(t) => t.is_contiguous(),
            Self::Host(_) => true,
        }
    }

    fn strides(&self) -> Option<&[i64]> {
        match self {
            Self::Tensor(t) => t.strides(),
            Self::Host(_) => None,
        }
    }

    fn raw_bytes(&self) -> nxrt_tensor::Result<&[u8]> {
        self.host_bytes()
    }

    fn strings(&self) -> Option<&Tensor> {
        match self {
            Self::Tensor(t) => t.strings(),
            Self::Host(_) => None,
        }
    }
}

/// Immutable names and obligations of one final graph. Direct executors
/// keep this inline. Routed contexts share it through the region program.
pub(super) struct InputPorts {
    pub(super) index: HashMap<String, ValueId>,
    required: Vec<ValueId>,
}

impl InputPorts {
    pub(super) fn bind_maps<'a>(
        &self,
        graph: &Graph,
        maps: &[(&str, &'a nxrt_tensor::map_sequence::MapValue)],
    ) -> Result<Vec<(ValueId, &'a nxrt_tensor::map_sequence::MapValue)>> {
        let mut bound_maps = Vec::with_capacity(maps.len());
        for &(name, map) in maps {
            let vid = *self
                .index
                .get(name)
                .ok_or_else(|| RuntimeError::InputNotFound { name: name.into() })?;
            let expected = super::ml_maps::map_types(graph.value(vid)).ok_or_else(|| {
                RuntimeError::SequenceOp {
                    op: "<graph input>".into(),
                    reason: format!(
                        "input '{name}' is not a supported map; bind tensor inputs separately"
                    ),
                }
            })?;
            let actual = (map.keys().dtype(), map.value_dtype());
            if expected != actual {
                return Err(RuntimeError::SequenceOp {
                    op: "<graph input>".into(),
                    reason: format!(
                        "input '{name}' expects map key and value types {expected:?}, got {actual:?}; supply a map matching both declared types"
                    ),
                });
            }
            if bound_maps.iter().any(|&(bound, _)| bound == vid) {
                return Err(RuntimeError::SequenceOp {
                    op: "<graph input>".into(),
                    reason: format!(
                        "map input '{name}' was supplied twice; provide one map per input"
                    ),
                });
            }
            bound_maps.push((vid, map));
        }
        Ok(bound_maps)
    }

    pub(super) fn new(graph: &Graph) -> Self {
        let mut index = HashMap::new();
        let mut required = Vec::new();
        for &id in graph.inputs() {
            if graph.is_constant_initializer(id) {
                continue;
            }
            if !graph.is_initializer(id) {
                required.push(id);
            }
            if let Some(name) = &graph.value(id).name {
                index.insert(name.clone(), id);
            }
        }
        Self { index, required }
    }

    pub(super) fn arguments(&self) -> SuppliedHostInputs {
        SuppliedHostInputs::with_capacity(self.required.len())
    }

    /// Collect positions and dimensions before checking duplicate owners.
    /// A selected executor can still contribute physical bindings and
    /// omitted defaults before the ownership check.
    pub(super) fn collect<'a, I: RunInput>(
        &self,
        graph: &Graph,
        supplied: &mut SuppliedHostInputs,
        inputs: &[(&str, I)],
        metadata: impl Fn(ValueId) -> (DataType, Option<&'a Shape>),
    ) -> Result<()> {
        for (argument, &(name, ref tensor)) in inputs.iter().enumerate() {
            let &id = self
                .index
                .get(name)
                .ok_or_else(|| RuntimeError::InputNotFound { name: name.into() })?;
            if super::ml_maps::is_map(graph.value(id)) {
                return Err(RuntimeError::SequenceOp {
                    op: "<graph input>".into(),
                    reason: format!(
                        "input '{name}' is a map, not a tensor; bind it via run_outputs_with_maps"
                    ),
                });
            }
            require_contiguous(name, tensor)?;
            let (dtype, shape) = metadata(id);
            validate_dtype(name, dtype, tensor.dtype())?;
            if let Some(shape) = shape {
                bind_dimensions(graph, name, shape, tensor.shape(), &mut supplied.extents)?;
            }
            supplied.record(id, argument);
        }
        supplied.finish();
        Ok(())
    }

    pub(super) fn require_all(
        &self,
        supplied: &mut SuppliedHostInputs,
        external: impl Fn(ValueId) -> bool,
        missing: impl Fn(ValueId) -> RuntimeError,
    ) -> Result<()> {
        for &id in &self.required {
            if !supplied.contains(id) && !external(id) {
                supplied.clear();
                return Err(missing(id));
            }
        }
        Ok(())
    }
}

pub(super) fn validate_dtype(name: &str, expected: DataType, got: DataType) -> Result<()> {
    if expected != got {
        return Err(RuntimeError::DtypeMismatch {
            name: name.into(),
            expected: format!("{expected:?}"),
            got: format!("{got:?}"),
        });
    }
    Ok(())
}

pub(super) fn require_contiguous(name: &str, tensor: &impl RunInput) -> Result<()> {
    // Ordinary host uploads borrow/copy a contiguous byte prefix. A
    // custom strided Tensor must never be silently reinterpreted as
    // dense storage; explicit fixed-stride bindings carry that layout.
    if !tensor.is_contiguous() {
        return Err(RuntimeError::Internal(format!(
            "host input '{name}' has non-contiguous strides {:?} for {:?} shape {:?}; ordinary host input uploads require contiguous storage: materialize a contiguous host tensor or use allocate_device_binding_fixed_strides to preserve a physical layout",
            tensor.strides(),
            tensor.dtype(),
            tensor.shape()
        )));
    }
    Ok(())
}

pub(super) fn bind_dimensions(
    graph: &Graph,
    name: &str,
    decl: &[Dim],
    shape: &[usize],
    bindings: &mut HashMap<SymbolId, usize>,
) -> Result<()> {
    if decl.len() != shape.len() {
        return Err(RuntimeError::RankMismatch {
            name: name.to_string(),
            expected: decl.len(),
            got: shape.len(),
        });
    }
    for (dim, &actual) in decl.iter().zip(shape) {
        match dim {
            Dim::Static(n) if *n != actual => {
                return Err(RuntimeError::ShapeMismatch {
                    name: name.to_string(),
                    expected: as_static_shape(decl).unwrap_or_default(),
                    got: shape.to_vec(),
                });
            }
            Dim::Static(_) => {}
            Dim::Symbolic(s) => {
                if let Some(&prev) = bindings.get(s) {
                    if prev != actual {
                        let sym = graph
                            .symbol_constraints
                            .get(s)
                            .and_then(|c| c.name.clone())
                            .unwrap_or_else(|| format!("symbol#{}", s.0));
                        return Err(RuntimeError::SymbolConflict {
                            symbol: sym,
                            first: prev,
                            second: actual,
                        });
                    }
                } else {
                    bindings.insert(*s, actual);
                }
            }
        }
    }
    Ok(())
}

/// Read-only source ports for all execution contexts of a region program.
pub struct TensorInputPlan {
    graph: Arc<Graph>,
    ports: InputPorts,
}

impl TensorInputPlan {
    /// Resolve typed Host arguments before any region can submit work.
    pub fn bind_maps<'a>(
        &self,
        maps: &[(&str, &'a nxrt_tensor::map_sequence::MapValue)],
    ) -> Result<Vec<(ValueId, &'a nxrt_tensor::map_sequence::MapValue)>> {
        self.ports.bind_maps(&self.graph, maps)
    }

    pub fn new(graph: &Arc<Graph>) -> Self {
        Self {
            graph: graph.clone(),
            ports: InputPorts::new(graph),
        }
    }

    /// Allocate the reusable argument positions for one execution context.
    pub fn arguments(&self) -> SuppliedHostInputs {
        self.ports.arguments()
    }

    /// Validate a complete invocation. A rejected bind clears positions
    /// and dimensions without invalidating another context's feeds.
    pub fn bind(
        &self,
        supplied: &mut SuppliedHostInputs,
        inputs: RegionInputs<'_>,
        external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        supplied.clear();
        let result = match inputs {
            RegionInputs::Tensors(values) => self.bind_inputs(supplied, values, external),
            RegionInputs::Host(values) | RegionInputs::ScopedHost(values) => {
                for (name, view) in values {
                    view.try_as_bytes().map_err(|error| {
                        RuntimeError::Internal(format!(
                            "cannot borrow Host input '{name}' before region dispatch: {error}"
                        ))
                    })?;
                }
                self.bind_inputs(supplied, values, external)
            }
        };
        if result.is_err() {
            supplied.clear();
        }
        result
    }

    fn bind_inputs<I: RunInput>(
        &self,
        supplied: &mut SuppliedHostInputs,
        inputs: &[(&str, I)],
        external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        let graph = &self.graph;
        self.ports.collect(graph, supplied, inputs, |id| {
            let port = graph.value(id);
            (port.dtype(), port.tensor_shape())
        })?;
        supplied.validate(inputs, &external)?;
        self.ports.require_all(supplied, external, |value| {
            let name = graph.value(value).name.as_deref().unwrap_or("<unnamed>");
            RuntimeError::Internal(format!(
                "missing required graph input '{name}' (value #{}); supply one matching tensor for this invocation",
                value.0
            ))
        })
    }
}

impl SuppliedHostInputs {
    /// Resolve a supplied port against this invocation's original slice.
    pub fn feed<'a>(&self, value: ValueId, inputs: RegionInputs<'a>) -> Option<RegionFeed<'a>> {
        let index = self.argument(value)?;
        Some(match inputs {
            RegionInputs::Tensors(values) => RegionFeed::Tensor(values.get(index)?.1),
            RegionInputs::Host(values) | RegionInputs::ScopedHost(values) => {
                RegionFeed::Host(&values.get(index)?.1)
            }
        })
    }
}

/// Entries are sorted and unique after validation, or empty after rejection.
/// Original argument positions preserve error precedence without reordering the
/// caller's inputs. Clearing this Copy-only Vec does not scan historical capacity.
pub struct SuppliedHostInputs {
    entries: Vec<(ValueId, usize)>,
    extents: HashMap<SymbolId, usize>,
}
impl SuppliedHostInputs {
    pub(super) fn with_capacity(required: usize) -> Self {
        Self {
            entries: Vec::with_capacity(required),
            extents: HashMap::new(),
        }
    }

    /// Dimensions resolved together with the argument positions for this call.
    pub fn extents(&self) -> &HashMap<SymbolId, usize> {
        &self.extents
    }

    // A direct executor also binds physical ports and omitted defaults, then
    // mutates its shape and workspace caches while reading these dimensions.
    pub(super) fn take_extents(&mut self) -> HashMap<SymbolId, usize> {
        std::mem::take(&mut self.extents)
    }

    pub(super) fn restore_extents(&mut self, extents: HashMap<SymbolId, usize>) {
        self.extents = extents;
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.extents.clear();
    }

    /// Shape binding owns the collection phase; queries start after `finish`.
    pub(super) fn record(&mut self, value: ValueId, argument: usize) {
        self.entries.push((value, argument));
    }

    pub(super) fn finish(&mut self) {
        self.entries.sort_unstable();
    }

    pub(super) fn validate<I>(
        &mut self,
        inputs: &[(&str, I)],
        is_external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        let conflict = self
            .entries
            .iter()
            .filter(|&&(value, _)| is_external(value))
            .map(|&(_, argument)| argument)
            .min();
        let duplicate = self
            .entries
            .windows(2)
            .filter(|pair| pair[0].0 == pair[1].0)
            .map(|pair| pair[1].1)
            .min();
        // The old input-order loop checked duplication before device conflicts.
        // Find the same earliest rejected argument after sorting canonical IDs.
        if let Some(argument) = duplicate.filter(|&at| conflict.is_none_or(|other| at <= other)) {
            self.entries.clear();
            let name = inputs[argument].0;
            return Err(RuntimeError::Internal(format!(
                "input '{name}' is supplied more than once as a host tensor; provide exactly one value for each input"
            )));
        }
        if let Some(argument) = conflict {
            self.entries.clear();
            let name = inputs[argument].0;
            return Err(RuntimeError::Internal(format!(
                "input '{name}' is bound both as a host tensor and an external buffer; supply exactly one owner for this input"
            )));
        }
        Ok(())
    }

    pub(super) fn contains(&self, value: ValueId) -> bool {
        self.argument(value).is_some()
    }

    fn argument(&self, value: ValueId) -> Option<usize> {
        self.entries
            .binary_search_by_key(&value, |&(value, _)| value)
            .ok()
            .map(|i| self.entries[i].1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tensor_plan_keeps_argument_positions_and_extents_together() {
        let mut graph = Graph::new();
        let length = graph.intern_symbol("length");
        let dim = Dim::Symbolic(length);
        let a = graph.create_named_value("a", DataType::Float32, vec![dim]);
        let b = graph.create_named_value("b", DataType::Float32, vec![dim]);
        graph.set_inputs(vec![a, b]);
        let plan = TensorInputPlan::new(&Arc::new(graph));
        let mut arguments = plan.arguments();
        let mut sibling = plan.arguments();
        let storage = arguments.entries.as_ptr();
        let x = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
        let y = Tensor::from_f32(&[1], &[3.]).unwrap();
        plan.bind(
            &mut arguments,
            RegionInputs::Tensors(&[("b", &x), ("a", &x)]),
            |_| false,
        )
        .unwrap();
        assert_eq!(arguments.argument(a), Some(1));
        assert_eq!(arguments.argument(b), Some(0));
        let other = [("a", &y), ("b", &y)];
        plan.bind(&mut sibling, RegionInputs::Tensors(&other), |_| false)
            .unwrap();
        assert_eq!(sibling.extents()[&length], 1);
        assert_eq!(sibling.argument(a), Some(0));
        assert_eq!(arguments.argument(a), Some(1));
        for feeds in [
            [("a", &x), ("b", &y)],
            [("b", &y), ("b", &y)],
            [("a", &x), ("typo", &x)],
        ] {
            assert!(
                plan.bind(&mut arguments, RegionInputs::Tensors(&feeds), |_| false)
                    .is_err()
            );
            assert_eq!(arguments.argument(a), None);
            assert!(arguments.extents().is_empty());
            assert_eq!(sibling.extents()[&length], 1);
            assert_eq!(arguments.argument(b), None);
            assert_eq!(sibling.argument(a), Some(0));
            assert_eq!(sibling.argument(b), Some(1));
        }
        plan.bind(
            &mut arguments,
            RegionInputs::Tensors(&[("a", &y), ("b", &y)]),
            |_| false,
        )
        .unwrap();
        assert_eq!(arguments.argument(a), Some(0));
        assert_eq!(arguments.argument(b), Some(1));
        assert_eq!(arguments.entries.as_ptr(), storage);
        assert_eq!(arguments.extents()[&length], 1);
        plan.bind(&mut arguments, RegionInputs::Tensors(&[]), |_| true)
            .unwrap();
        assert!(arguments.extents().is_empty());
        assert_eq!(arguments.argument(a), None);
    }

    fn index() -> HashMap<String, ValueId> {
        [("a", 9), ("alias_a", 9), ("b", 1), ("c", 50)]
            .into_iter()
            .map(|(name, id)| (name.into(), ValueId(id)))
            .collect()
    }
    fn bind_and_validate<I>(
        supplied: &mut SuppliedHostInputs,
        inputs: &[(&str, I)],
        index: &HashMap<String, ValueId>,
        is_external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        supplied.clear();
        for (argument, (name, _)) in inputs.iter().enumerate() {
            let Some(&value) = index.get(*name) else {
                supplied.clear();
                return Err(RuntimeError::InputNotFound {
                    name: (*name).into(),
                });
            };
            supplied.record(value, argument);
        }
        supplied.finish();
        supplied.validate(inputs, is_external)
    }
    #[test]
    fn membership_resolves_unsorted_ids_without_reordering_inputs() {
        let inputs = [("c", ()), ("a", ()), ("b", ())];
        let mut supplied = SuppliedHostInputs::with_capacity(3);
        bind_and_validate(&mut supplied, &inputs, &index(), |_| false).unwrap();
        for value in [1, 9, 50] {
            assert!(supplied.contains(ValueId(value)));
        }
        assert!(!supplied.contains(ValueId(2)));
        assert_eq!(inputs.map(|(name, _)| name), ["c", "a", "b"]);
    }
    #[test]
    fn rejection_keeps_original_argument_order_and_value_identity() {
        let mut supplied = SuppliedHostInputs::with_capacity(0);
        for (names, external, expected) in [
            (
                vec!["a", "b", "b", "a"],
                None,
                "input 'b' is supplied more than once",
            ),
            (
                vec!["a", "alias_a"],
                None,
                "input 'alias_a' is supplied more than once",
            ),
            (vec!["a", "b", "b"], Some(1), "input 'b' is bound both"),
            (
                vec!["a", "a", "b"],
                Some(1),
                "input 'a' is supplied more than once",
            ),
            (vec!["b", "a", "a"], Some(1), "input 'b' is bound both"),
        ] {
            let inputs = names.into_iter().map(|name| (name, ())).collect::<Vec<_>>();
            let error = bind_and_validate(&mut supplied, &inputs, &index(), |value| {
                external == Some(value.0)
            })
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
            assert!(supplied.entries.is_empty());
            bind_and_validate(&mut supplied, &[("c", ())], &index(), |_| false).unwrap();
            assert!(supplied.contains(ValueId(50)));
            assert!(!supplied.contains(ValueId(1)));
        }
    }
    #[test]
    fn sparse_retries_reuse_peak_storage_without_stale_membership() {
        let names = (0..128).map(|i| format!("input_{i}")).collect::<Vec<_>>();
        let index = names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), ValueId(i as u32)))
            .collect();
        let inputs = names
            .iter()
            .map(|name| (name.as_str(), ()))
            .collect::<Vec<_>>();
        let mut supplied = SuppliedHostInputs::with_capacity(0);
        bind_and_validate(&mut supplied, &inputs, &index, |_| false).unwrap();
        let capacity = supplied.entries.capacity();
        let owner = supplied.entries.as_ptr();
        assert!(capacity >= 128);
        for _ in 0..4 {
            bind_and_validate(&mut supplied, &[("input_3", ())], &index, |_| false).unwrap();
            assert!(supplied.contains(ValueId(3)));
            assert!(!supplied.contains(ValueId(127)));
            assert_eq!(supplied.entries.capacity(), capacity);
            assert_eq!(supplied.entries.as_ptr(), owner);
        }
        let error = bind_and_validate(
            &mut supplied,
            &[("input_3", ()), ("unknown", ())],
            &index,
            |_| false,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("unknown"), "{error}");
        assert!(supplied.entries.is_empty());
        bind_and_validate::<()>(&mut supplied, &[], &index, |_| false).unwrap();
        assert!(!supplied.contains(ValueId(3)));
        assert_eq!(supplied.entries.capacity(), capacity);
        assert_eq!(supplied.entries.as_ptr(), owner);
    }
}
