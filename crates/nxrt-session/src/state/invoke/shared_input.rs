//! Admission of one logical input shared across graph sessions.
use super::*;
use nxrt_ir::state::KvEmptyError;

#[derive(Clone)]
pub enum StateOwner {
    Kv(KvOwner),
    Bundle(BundleOwner),
}

impl StateOwner {
    /// Choose a fresh Host owner from a qualified graph type. The capacity
    /// bounds only KV history. Fixed fields follow the graph's schema.
    pub fn host(domain: &str, name: &str, kv_capacity: NonZeroUsize) -> Result<Self> {
        match (domain, name) {
            (state::DOMAIN, "KVCache") => Ok(KvOwner::dense(kv_capacity).into()),
            (state::DOMAIN, "TensorBundle") => Ok(BundleOwner::new().into()),
            _ => Err(rejected(format!(
                "no Host state owner for {domain}::{name}, use a supported opaque graph type"
            ))),
        }
    }
}

impl From<KvOwner> for StateOwner {
    fn from(owner: KvOwner) -> Self {
        Self::Kv(owner)
    }
}
impl From<BundleOwner> for StateOwner {
    fn from(owner: BundleOwner) -> Self {
        Self::Bundle(owner)
    }
}

#[derive(Clone)]
enum Input {
    Kv(KvOwner, KvRequirements),
    Bundle(BundleBinding, Option<Arc<[usize]>>),
}

/// Intersection of the graph constraints on one immutable value. An empty
/// initializer needs at least one entrypoint that can consume empty history.
/// Other entrypoints still enforce nonempty history when actually invoked.
#[derive(Clone)]
pub struct SharedStateInput(Input);

/// A checked, exact transfer of one pinned value into a different owner.
/// Does not reserve destination resources or publish the new value.
#[must_use]
pub struct StateMigration<'a> {
    target: MigrationTarget<'a>,
    source: StateValue,
    bytes: usize,
}

enum MigrationTarget<'a> {
    Kv {
        owner: &'a KvOwner,
        route: value::KvTransfer,
        staging: usize,
        bound: Option<HostTransferFootprint>,
    },
    Bundle(&'a BundleBinding),
}

impl StateMigration<'_> {
    /// Additional backing for an append after this import. The destination
    /// is fresh, so other writers to the source cannot occupy its tail.
    pub fn kv_append_footprint(&self, rows: NonZeroUsize) -> Result<KvAppendFootprint> {
        match self.target {
            MigrationTarget::Kv { owner, .. } => {
                owner.imported_append_footprint(self.source.history()?, rows)
            }
            MigrationTarget::Bundle(_) => Err(rejected(
                "expected a KVCache slot for an append forecast, omit TensorBundle slots".into(),
            )),
        }
    }

    /// The selected path, independent of the receiver's other capabilities.
    /// None denotes a TensorBundle field copy.
    pub fn kv_transfer(&self) -> Option<KvTransfer> {
        match self.target {
            MigrationTarget::Kv { route, .. } => Some(route),
            MigrationTarget::Bundle(_) => None,
        }
    }

    /// Logical Host payload, excluding staging and physical store overhead.
    pub fn payload_bytes(&self) -> usize {
        self.bytes
    }

    /// Peak temporary Host tensor payload for KV conversion. Excludes the
    /// destination, allocator overhead and store-private workspace.
    pub fn kv_staging_bytes(&self) -> usize {
        match self.target {
            MigrationTarget::Kv { staging, .. } => staging,
            MigrationTarget::Bundle(_) => 0,
        }
    }

    /// Price the receiving storage and all simultaneous transfer scratch.
    /// This optional forecast never reserves resources or exports the pin.
    pub fn host_footprint(&self) -> Result<HostTransferFootprint> {
        match self.target {
            MigrationTarget::Kv { owner, staging, .. } => owner
                .import_footprint(self.source.history()?)?
                .with_staging(staging),
            MigrationTarget::Bundle(_) => Ok(HostTransferFootprint {
                retained_bytes: self.bytes as u64,
                scratch_bytes: 0,
            }),
        }
    }

    /// Price this transfer and require staging to fit both parts of this
    /// forecast. This replaces any earlier bound without reserving memory.
    /// Bundle copies have a fixed cost for the lifetime of the pin.
    pub fn bind_host_footprint(&mut self) -> Result<HostTransferFootprint> {
        let cost = self.host_footprint()?;
        if let MigrationTarget::Kv { bound, .. } = &mut self.target {
            *bound = Some(cost);
        }
        Ok(cost)
    }

    pub fn stage(self, allocator: &crate::HostTensorAllocator) -> Result<StateValue> {
        match self.target {
            MigrationTarget::Kv {
                owner,
                route,
                bound,
                ..
            } => owner.migrate(route, &self.source, allocator, bound),
            MigrationTarget::Bundle(binding) => {
                let (_, fields) = self.source.copy_bundle_fields(Some(allocator))?;
                binding.retain(fields, None)
            }
        }
    }
}

impl InvocationSession {
    pub fn shared_state_input(&self, input: &str) -> Result<SharedStateInput> {
        Ok(self.state_input(input)?.1.clone())
    }
}

impl SharedStateInput {
    pub(in crate::state) fn fixed_bundle(owner: BundleOwner, spec: state::BundleSpec) -> Self {
        Self(Input::Bundle(
            BundleBinding {
                owner,
                spec: Arc::new(spec),
            },
            None,
        ))
    }

    pub(in crate::state) fn fixed_fields<'a>(&self, value: &'a StateValue) -> Result<&'a [Tensor]> {
        self.validate(value)?;
        if let Input::Bundle(..) = &self.0
            && let Some(fields) = value.dense()
        {
            return Ok(fields);
        }
        Err(rejected(
            "fixed feedback requires a dense TensorBundle, materialize the fields first".into(),
        ))
    }

    pub(super) fn bind(
        port: &InvocationPort,
        owner: StateOwner,
        schema: &state::NativeSchema,
    ) -> Result<Self> {
        match (&port.kind, owner) {
            (
                InvocationType::State {
                    requirements: StateRequirements::Kv { constraints, .. },
                    ..
                },
                StateOwner::Kv(owner),
            ) => Ok(Self(Input::Kv(owner, *constraints))),
            (
                InvocationType::State {
                    requirements: StateRequirements::Bundle(spec),
                    ..
                },
                StateOwner::Bundle(owner),
            ) => Ok(Self(Input::Bundle(
                BundleBinding {
                    owner,
                    spec: spec.clone(),
                },
                schema.empty_bundle_shape(port.id).map(Arc::from),
            ))),
            _ => Err(rejected(format!(
                "input {:?} requires an owner matching its opaque type, got incompatible owner",
                port.name
            ))),
        }
    }

    pub fn intersect(self, other: Self) -> Result<Self> {
        match (self.0, other.0) {
            (Input::Bundle(a, shape), Input::Bundle(b, other)) => {
                a.accepts(&b)?;
                // Every consumer must independently prove the same seed.
                let common = if shape == other { shape } else { None };
                Ok(Self(Input::Bundle(a, common)))
            }
            (Input::Kv(owner, a), Input::Kv(other, b)) => {
                if !owner.same_owner(&other) {
                    return Err(rejected(
                        "different state owners, bind both inputs to the same owner".into(),
                    ));
                }
                let constraints = a
                    .shared_with(b)
                    .map_err(|reason| rejected(format!("{reason}, bind separate slots")))?;
                Ok(Self(Input::Kv(owner, constraints)))
            }
            _ => Err(rejected(
                "cannot bind KVCache and TensorBundle to one slot, use separate slots".into(),
            )),
        }
    }

    pub(super) fn kv(&self) -> Result<(&KvOwner, KvRequirements)> {
        match &self.0 {
            Input::Kv(owner, r) => Ok((owner, *r)),
            Input::Bundle(..) => Err(rejected(
                "TensorBundle requires all fields, supply initial_fields instead of a KV history"
                    .into(),
            )),
        }
    }

    pub fn kv_requirements(&self) -> Result<KvRequirements> {
        Ok(self.kv()?.1)
    }

    /// Check that all consumers and the selected store can recover these
    /// exact rows before acquiring staging storage for a checkpoint.
    pub fn check_exact_kv_import(&self, history: KvHistory) -> Result<()> {
        self.exact_receiver(history).map(|_| ())
    }

    pub(super) fn exact_receiver(&self, history: KvHistory) -> Result<(&KvOwner, KvImport)> {
        let (owner, requirements) = self.kv()?;
        requirements.validate_history(history).map_err(|why| {
            rejected(format!(
                "cannot restore KV history, {why}. Select a compatible checkpoint"
            ))
        })?;
        Ok((owner, owner.check_exact_import(history)?))
    }

    /// Validate all concrete field shapes in schema order, including
    /// equalities across fields, before allocating or reading any payload.
    pub fn check_bundle_shapes(&self, shapes: &[&[usize]]) -> Result<()> {
        self.bundle_receiver(shapes).map(|_| ())
    }

    fn bundle_receiver(&self, shapes: &[&[usize]]) -> Result<&BundleBinding> {
        let Input::Bundle(binding, _) = &self.0 else {
            return Err(rejected(
                "expected TensorBundle, use read_kv_rows for KVCache".into(),
            ));
        };
        binding.check_shapes(shapes)?;
        Ok(binding)
    }

    /// Read exactly the fields written by [StateValue::write_bundle_fields].
    /// The caller must verify the schema, names and dtypes before supplying
    /// the shapes in schema order. Failed reads release all provisional fields.
    pub fn read_bundle_fields(
        &self,
        shapes: &[&[usize]],
        allocator: &crate::HostTensorAllocator,
        reader: &mut dyn std::io::Read,
    ) -> Result<StateValue> {
        let binding = self.bundle_receiver(shapes)?;
        let mut pending = Vec::with_capacity(shapes.len());
        for (field, shape) in binding.spec.fields.iter().zip(shapes) {
            let mut value =
                crate::PendingHostTensor::new(allocator.zeros(field.dtype, shape.to_vec())?);
            let bytes = value.unique_host_bytes_mut()?;
            reader
                .read_exact(bytes)
                .map_err(|source| crate::SessionError::BundleFieldIo {
                    operation: "read",
                    schema: binding.spec.schema.clone(),
                    field: field.name.clone(),
                    source,
                })?;
            if field.dtype == DataType::Bool && bytes.iter().any(|&b| b > 1) {
                return Err(rejected(format!(
                    "invalid Bool field {:?} in bundle {:?}, restore an intact stream with only 0 or 1",
                    field.name, binding.spec.schema
                )));
            }
            pending.push(value);
        }
        // The allocator created independent dense fields in verified schema
        // order. Keep all of them provisional through the final Bool check.
        binding.retain_checked(pending.into_iter().map(crate::PendingHostTensor::publish))
    }

    pub fn bundle_spec(&self) -> Option<&state::BundleSpec> {
        match &self.0 {
            Input::Bundle(b, _) => Some(&b.spec),
            _ => None,
        }
    }

    /// All consumers agree on a zero-length append history.
    pub fn supports_empty_bundle(&self) -> bool {
        matches!(self.0, Input::Bundle(_, Some(_)))
    }

    /// Create a fresh immutable value only on explicit request. A fixed
    /// shape proves the size, never that zeros are a meaningful seed.
    pub fn zeroed_fields(&self, allocator: &crate::HostTensorAllocator) -> Result<StateValue> {
        let Input::Bundle(binding, _) = &self.0 else {
            return Err(rejected(
                "zero initialization requires a TensorBundle, use empty or initial for KVCache"
                    .into(),
            ));
        };
        let shapes = binding
            .spec
            .fields
            .iter()
            .map(|f| {
                nxrt_ir::as_static_shape(&f.shape).ok_or_else(|| {
                    rejected(format!(
                        "cannot zero symbolic field {:?}, supply initial_fields",
                        f.name
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let fields = bundle::allocate_fields(
            binding
                .spec
                .fields
                .iter()
                .zip(shapes)
                .map(|(field, shape)| allocator.zeros(field.dtype, shape)),
        )?;
        binding.retain(fields, None)
    }

    pub fn initial_fields(&self, fields: Vec<(&str, Tensor)>) -> Result<StateValue> {
        match &self.0 {
            Input::Bundle(b, _) => b.initial(fields),
            _ => Err(rejected(
                "KVCache requires a key/value pair, use initial".into(),
            )),
        }
    }

    // Both admission paths enforce the same graph contract. Only a
    // compatible value can be classified as shared or foreign.
    fn shares_owner(&self, value: &StateValue) -> Result<bool> {
        match &self.0 {
            Input::Kv(owner, r) => {
                let history = value.history()?;
                r.validate_history(history).map_err(|why| {
                    rejected(format!(
                        "incompatible KVCache, {why}. Select a compatible state version"
                    ))
                })?;
                Ok(owner.owns(value))
            }
            Input::Bundle(binding, _) => {
                let other = value
                    .bundle()
                    .ok_or_else(|| rejected("expected TensorBundle, got KVCache".into()))?;
                binding.check_schema(other)?;
                Ok(binding.same_owner(other))
            }
        }
    }

    /// Check initializer compatibility without copying or exporting data.
    pub fn validate(&self, value: &StateValue) -> Result<()> {
        if !self.shares_owner(value)? {
            let kind = match &self.0 {
                Input::Kv(..) => "KVCache",
                Input::Bundle(..) => "TensorBundle",
            };
            return Err(rejected(format!(
                "foreign {kind} owner, explicitly bind the same owner in both sessions"
            )));
        }
        Ok(())
    }

    /// Return None for an already shared value. A zero-byte migration still
    /// creates a fresh version with the receiving owner, even for empty KV.
    pub fn plan_migration(&self, value: &StateValue) -> Result<Option<StateMigration<'_>>> {
        if self.shares_owner(value)? {
            return Ok(None);
        }
        let target = match &self.0 {
            Input::Kv(owner, _) => {
                let (route, staging) = owner.plan_migration(value)?;
                MigrationTarget::Kv {
                    owner,
                    route,
                    staging,
                    bound: None,
                }
            }
            Input::Bundle(binding, _) => MigrationTarget::Bundle(binding),
        };
        Ok(Some(StateMigration {
            target,
            source: value.clone(),
            bytes: value.export_bytes()?,
        }))
    }

    /// Import one pair that must satisfy all consumers of this shared slot.
    pub fn initial(&self, name: &str, pair: [crate::Tensor; 2]) -> Result<StateValue> {
        let (owner, r) = self.kv()?;
        let ([batch, heads, length, key_width], [_, _, _, value_width]) =
            (pair[0].shape.as_slice(), pair[1].shape.as_slice())
        else {
            return Err(rejected(format!(
                "KVCache {name:?} requires rank-four key and value tensors, got {:?} and {:?}",
                pair[0].shape, pair[1].shape
            )));
        };
        let history = super::KvHistory {
            batch: *batch,
            heads: *heads,
            length: *length,
            key_width: *key_width,
            value_width: *value_width,
        };
        r.validate_history(history).map_err(|why| {
            rejected(format!(
                "cannot initialize KVCache {name:?}, {why}. Supply a compatible K/V pair"
            ))
        })?;
        if history.length > owner.capacity().get() {
            return Err(rejected(format!(
                "KVCache {name:?} got {history:?}, supply {r:?} within capacity {}",
                owner.capacity()
            )));
        }
        owner.create(history, pair)
    }

    pub fn empty(&self) -> Result<StateValue> {
        self.create_empty("shared input", None)
    }

    /// Supply dynamic dimensions after intersecting all consuming sessions.
    pub fn empty_with(&self, history: KvHistory) -> Result<StateValue> {
        self.create_empty("shared input", Some(history))
    }

    pub(super) fn create_empty(
        &self,
        name: &str,
        supplied: Option<KvHistory>,
    ) -> Result<StateValue> {
        if let (Input::Bundle(binding, shape), None) = (&self.0, supplied) {
            let shape = shape.as_ref().ok_or_else(|| rejected(format!(
                "cannot initialize empty TensorBundle {name:?} without a proven append and fixed remaining dimensions, supply initial_fields"
            )))?;
            let field = &binding.spec.fields[0];
            let empty = Tensor::zeros(field.dtype, shape.to_vec())?;
            return binding.initial(vec![(&field.name, empty)]);
        }
        let (owner, r) = self.kv()?;
        let history = match supplied {
            None => r.empty_history().map_err(|why| {
                let remedy = match why {
                    KvEmptyError::NeedsFullBank(_) => "import the complete K/V pair via initial()",
                    KvEmptyError::NeedsRows => "import a nonempty pair via initial()",
                    KvEmptyError::NeedsDimensions => {
                        "supply missing dimensions via empty_with() or import history via initial()"
                    }
                };
                rejected(format!(
                    "cannot initialize empty KVCache {name:?} with {r:?}, {why}, {remedy}"
                ))
            })?,
            Some(h) if h.length == 0 && r.validate_history(h).is_ok() => h,
            Some(h) => {
                return Err(rejected(format!(
                    "cannot initialize {name:?} with {h:?}, supply compatible empty dimensions for {r:?} or existing rows via initial()"
                )));
            }
        };
        owner.empty(history)
    }
}
