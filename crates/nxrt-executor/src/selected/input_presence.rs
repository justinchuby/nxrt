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

pub(super) fn index_inputs(graph: &Graph) -> (HashMap<String, ValueId>, Vec<ValueId>) {
    let mut input_index = HashMap::new();
    let mut required_inputs = Vec::new();
    for &vid in graph.inputs() {
        if graph.is_constant_initializer(vid) {
            continue;
        }
        if !graph.is_initializer(vid) {
            required_inputs.push(vid);
        }
        if let Some(name) = &graph.value(vid).name {
            input_index.insert(name.clone(), vid);
        }
    }

    (input_index, required_inputs)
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

/// Input ports of a tensor-only region plan. A bind retains only positions,
/// never a tensor or pointer. The caller passes the same argument slice to
/// each region and binds again before dispatching a new invocation.
pub struct TensorInputPlan<G = Arc<Graph>> {
    graph: G,
    index: HashMap<String, ValueId>,
    required: Vec<ValueId>,
    supplied: SuppliedHostInputs,
}

impl TensorInputPlan {
    pub fn new(graph: &Arc<Graph>) -> Self {
        Self::from_graph(Arc::clone(graph))
    }
}

impl<G: std::ops::Deref<Target = Graph>> TensorInputPlan<G> {
    /// Index either a borrowed final graph or a shared region graph.
    pub fn from_graph(graph: G) -> Self {
        let (index, required) = index_inputs(&graph);
        let supplied = SuppliedHostInputs::with_capacity(index.len());
        Self {
            graph,
            index,
            required,
            supplied,
        }
    }

    /// Validate all arguments against the graph and the already admitted
    /// external ports before the first region can touch a caller's outputs.
    pub fn bind(
        &mut self,
        inputs: RegionInputs<'_>,
        external: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        self.bind_extents(inputs, external).map(|_| ())
    }

    /// Return the exact symbol bindings validated for this call. Replays
    /// must resolve their geometry from these feeds, never the last call.
    pub fn bind_extents(
        &mut self,
        inputs: RegionInputs<'_>,
        external: impl Fn(ValueId) -> bool,
    ) -> Result<HashMap<SymbolId, usize>> {
        self.supplied.clear();
        let result = match inputs {
            RegionInputs::Tensors(values) => self.bind_inputs(values, external),
            RegionInputs::Host(values) | RegionInputs::ScopedHost(values) => {
                for (name, view) in values {
                    view.try_as_bytes().map_err(|error| {
                        RuntimeError::Internal(format!(
                            "cannot borrow Host input '{name}' before region dispatch: {error}"
                        ))
                    })?;
                }
                self.bind_inputs(values, external)
            }
        };
        if result.is_err() {
            self.supplied.clear();
        }
        result
    }

    fn bind_inputs<I: RunInput>(
        &mut self,
        inputs: &[(&str, I)],
        external: impl Fn(ValueId) -> bool,
    ) -> Result<HashMap<SymbolId, usize>> {
        let graph = &self.graph;
        let mut symbols = HashMap::new();
        for (argument, &(name, ref tensor)) in inputs.iter().enumerate() {
            let &id = self
                .index
                .get(name)
                .ok_or_else(|| RuntimeError::InputNotFound { name: name.into() })?;
            let port = graph.value(id);
            require_contiguous(name, tensor)?;
            if tensor.dtype() != port.dtype() {
                return Err(RuntimeError::DtypeMismatch {
                    name: name.into(),
                    expected: format!("{:?}", port.dtype()),
                    got: format!("{:?}", tensor.dtype()),
                });
            }
            if let Some(shape) = port.tensor_shape() {
                bind_dimensions(graph, name, shape, tensor.shape(), &mut symbols)?;
            }
            self.supplied.record(id, argument);
        }
        self.supplied.finish();
        self.supplied.validate(inputs, &external)?;
        for &value in &self.required {
            if !self.supplied.contains(value) && !external(value) {
                let name = graph.value(value).name.as_deref().unwrap_or("<unnamed>");
                return Err(RuntimeError::Internal(format!(
                    "missing required graph input '{name}' (value #{}); supply one matching tensor for this invocation",
                    value.0
                )));
            }
        }
        Ok(symbols)
    }

    /// Resolve a supplied port against this invocation's original slice.
    pub fn feed<'a>(&self, value: ValueId, inputs: RegionInputs<'a>) -> Option<RegionFeed<'a>> {
        let index = self.supplied.argument(value)?;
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
pub(super) struct SuppliedHostInputs {
    entries: Vec<(ValueId, usize)>,
}
impl SuppliedHostInputs {
    pub(super) fn with_capacity(required: usize) -> Self {
        Self {
            entries: Vec::with_capacity(required),
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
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
    fn tensor_plan_validates_aliases_and_reuses_only_argument_storage() {
        let mut graph = Graph::new();
        let dim = Dim::Symbolic(graph.intern_symbol("length"));
        let a = graph.create_named_value("a", DataType::Float32, vec![dim]);
        let b = graph.create_named_value("b", DataType::Float32, vec![dim]);
        graph.set_inputs(vec![a, b]);
        let mut plan = TensorInputPlan::new(&Arc::new(graph));
        let storage = plan.supplied.entries.as_ptr();
        let x = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
        let y = Tensor::from_f32(&[1], &[3.]).unwrap();
        plan.bind(RegionInputs::Tensors(&[("b", &x), ("a", &x)]), |_| false)
            .unwrap();
        assert_eq!(plan.supplied.argument(a), Some(1));
        assert_eq!(plan.supplied.argument(b), Some(0));
        for feeds in [
            [("a", &x), ("b", &y)],
            [("b", &y), ("b", &y)],
            [("a", &x), ("typo", &x)],
        ] {
            assert!(plan.bind(RegionInputs::Tensors(&feeds), |_| false).is_err());
            assert_eq!(plan.supplied.argument(a), None);
            assert_eq!(plan.supplied.argument(b), None);
        }
        plan.bind(RegionInputs::Tensors(&[("a", &y), ("b", &y)]), |_| false)
            .unwrap();
        assert_eq!(plan.supplied.argument(a), Some(0));
        assert_eq!(plan.supplied.argument(b), Some(1));
        assert_eq!(plan.supplied.entries.as_ptr(), storage);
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
