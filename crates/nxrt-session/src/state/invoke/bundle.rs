//! Immutable tensor state with checked version transitions. A binding
//! identifies the sharing authority and the exact schema proved by its graph.
use super::*;
use crate::PendingHostTensor;
use nxrt_ir::{Dim, SymbolId, state::BundleSpec};

// Only for fresh allocations. If a later field is refused, release earlier
// buffers immediately instead of admitting a partial bundle to the idle pool.
pub(super) fn allocate_fields(
    fields: impl Iterator<Item = std::result::Result<Tensor, crate::TensorError>>,
) -> Result<Vec<Tensor>> {
    let pending = fields
        .map(|field| field.map(PendingHostTensor::new))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(pending
        .into_iter()
        .map(PendingHostTensor::publish)
        .collect())
}

/// A fresh owner grants one sharing domain. Clone this token to permit
/// handoff between sessions that also agree on the full logical schema.
#[derive(Clone)]
pub struct BundleOwner(Arc<()>);

impl BundleOwner {
    pub fn new() -> Self {
        Self(Arc::new(()))
    }
}

impl Default for BundleOwner {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone)]
pub(super) struct BundleBinding {
    pub(super) owner: BundleOwner,
    pub(super) spec: Arc<BundleSpec>,
}

/// The caller's retained binding can belong to another graph. Only this
/// output's proved transition can change a concrete extent.
pub(super) struct Prior<'a> {
    fields: &'a [Tensor],
    append: Option<(usize, usize)>,
}

impl InvocationPort {
    pub(super) fn prior<'a, 'b>(
        &self,
        value: &'a StateValue,
        feed: impl Fn(&str) -> Option<Input<'b>>,
    ) -> Result<Prior<'a>> {
        let fields = value.dense().expect("validated bundle");
        let append = if let Some((axis, name)) = &self.append {
            let length = feed(name)
                .and_then(|t| t.shape().get(*axis))
                .and_then(|n| fields[0].shape[*axis].checked_add(*n))
                .ok_or_else(|| {
                    rejected(format!(
                        "bundle output {:?} needs a representable append from {name:?} axis {axis}",
                        self.name
                    ))
                })?;
            Some((*axis, length))
        } else {
            None
        };
        Ok(Prior { fields, append })
    }
}

impl BundleBinding {
    pub(super) fn accepts(&self, other: &Self) -> Result<()> {
        if !self.same_owner(other) {
            return Err(rejected(
                "foreign TensorBundle owner, bind both inputs to the same owner".into(),
            ));
        }
        self.check_schema(other)
    }

    pub(super) fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.owner.0, &other.owner.0)
    }

    pub(super) fn check_schema(&self, other: &Self) -> Result<()> {
        if !Arc::ptr_eq(&self.spec, &other.spec) {
            self.spec.check_compatible(&other.spec).map_err(rejected)?;
        }
        Ok(())
    }

    pub(super) fn initial(&self, fields: Vec<(&str, Tensor)>) -> Result<StateValue> {
        self.check_count(fields.len())?;
        let mut values = Vec::with_capacity(fields.len());
        for (i, (name, value)) in fields.into_iter().enumerate() {
            let expected = &self.spec.fields[i].name;
            if name != expected {
                return Err(rejected(format!(
                    "bundle {:?} field {i} expects {expected:?}, got {name:?}, supply fields in schema order",
                    self.spec.schema
                )));
            }
            values.push(value);
        }
        self.retain(values, None)
    }

    fn check_count(&self, count: usize) -> Result<()> {
        if count != self.spec.fields.len() {
            return Err(rejected(format!(
                "bundle {:?} requires {} fields, got {}",
                self.spec.schema,
                self.spec.fields.len(),
                count
            )));
        }
        Ok(())
    }

    fn check_field(&self, i: usize, dtype: DataType, shape: &[usize]) -> Result<()> {
        let f = &self.spec.fields[i];
        if dtype != f.dtype
            || shape.len() != f.shape.len()
            || f.shape
                .iter()
                .zip(shape)
                .any(|(&d, &n)| d.as_static().is_some_and(|k| k != n))
        {
            return Err(rejected(format!(
                "bundle {:?} field {:?} requires {:?} {:?}, got {dtype:?} {shape:?}",
                self.spec.schema, f.name, f.dtype, f.shape
            )));
        }
        Ok(())
    }

    pub(super) fn check_shapes(&self, shapes: &[&[usize]]) -> Result<()> {
        self.check_count(shapes.len())?;
        for (i, (field, &shape)) in self.spec.fields.iter().zip(shapes).enumerate() {
            self.check_field(i, field.dtype, shape)?;
            if shape.iter().any(|&n| i64::try_from(n).is_err())
                || nxrt_ir::checked_expected_bytes(field.dtype, shape)
                    .is_none_or(|bytes| bytes > isize::MAX as usize)
            {
                return Err(rejected(format!(
                    "bundle {:?} field {:?} exceeds Host limits for {:?} {shape:?}, restore a smaller tensor",
                    self.spec.schema, field.name, field.dtype
                )));
            }
        }
        bind_symbols(&self.spec, shapes.iter().copied(), &mut HashMap::new())
    }

    pub(super) fn check<'a>(
        &self,
        fields: impl ExactSizeIterator<Item = Input<'a>>,
        prior: Option<Prior<'_>>,
    ) -> Result<()> {
        self.check_count(fields.len())?;
        for (i, (f, t)) in self.spec.fields.iter().zip(fields).enumerate() {
            self.check_field(i, t.dtype(), t.shape())?;
            if let Some(old) = &prior {
                for (axis, &actual) in t.shape().iter().enumerate() {
                    let expected = match old.append {
                        Some((a, n)) if a == axis => n,
                        _ => old.fields[i].shape[axis],
                    };
                    if actual != expected {
                        return Err(rejected(format!(
                            "bundle {:?} field {:?} changed shape from {:?} to {:?}, axis {axis} requires {expected}, preserve all extents except a declared append",
                            self.spec.schema,
                            f.name,
                            old.fields[i].shape,
                            t.shape()
                        )));
                    }
                }
            }
            t.bytes()?;
        }
        Ok(())
    }

    // Validate every result before retaining any. Detach views and aliases
    // from the EP workspace, sibling fields, public outputs and caller feeds.
    pub(super) fn retain(
        &self,
        fields: Vec<Tensor>,
        prior: Option<Prior<'_>>,
    ) -> Result<StateValue> {
        let initial = prior.is_none();
        self.check(fields.iter().map(Input::Tensor), prior)?;
        if initial {
            bind_symbols(
                &self.spec,
                fields.iter().map(|t| t.shape.as_slice()),
                &mut HashMap::new(),
            )?;
        }
        self.retain_checked(fields.into_iter())
    }

    pub(super) fn retain_checked(
        &self,
        fields: impl Iterator<Item = Tensor>,
    ) -> Result<StateValue> {
        let fields = fields
            .map(Tensor::into_owned_host_contiguous)
            .collect::<std::result::Result<Box<[_]>, _>>()?;
        Ok(StateValue::from_bundle(self.clone(), fields))
    }
}

// Use the receiving graph's symbols. The owner may have been initialized
// by another component whose symbol IDs are unrelated.
pub(super) fn bind_symbols<'a>(
    spec: &BundleSpec,
    shapes: impl IntoIterator<Item = &'a [usize]>,
    symbols: &mut HashMap<SymbolId, usize>,
) -> Result<()> {
    for (field, shape) in spec.fields.iter().zip(shapes) {
        for (axis, (&dim, &extent)) in field.shape.iter().zip(shape).enumerate() {
            if let Dim::Symbolic(id) = dim {
                let expected = *symbols.entry(id).or_insert(extent);
                if expected != extent {
                    return Err(rejected(format!(
                        "bundle {:?} field {:?} axis {axis} needs extent {expected} for {id:?}, got {extent}",
                        spec.schema, field.name
                    )));
                }
            }
        }
    }
    Ok(())
}
