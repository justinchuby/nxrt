//! Immutable shape-invariant tensor state. A binding identifies both the authorization
//! to share and the exact schema that its graph proved before execution.
use super::*;
use nxrt_ir::{Dim, SymbolId, state::BundleSpec};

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

impl BundleBinding {
    pub(super) fn accepts(&self, other: &Self) -> Result<()> {
        if !Arc::ptr_eq(&self.owner.0, &other.owner.0) {
            return Err(rejected(
                "foreign TensorBundle owner, bind both inputs to the same owner".into(),
            ));
        }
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

    pub(super) fn check<'a>(
        &self,
        fields: impl ExactSizeIterator<Item = &'a Tensor>,
        prior: Option<&[Tensor]>,
    ) -> Result<()> {
        self.check_count(fields.len())?;
        for (i, (f, t)) in self.spec.fields.iter().zip(fields).enumerate() {
            if t.dtype != f.dtype
                || t.shape.len() != f.shape.len()
                || f.shape
                    .iter()
                    .zip(&t.shape)
                    .any(|(&d, &n)| d.as_static().is_some_and(|k| k != n))
            {
                return Err(rejected(format!(
                    "bundle {:?} field {:?} requires {:?} {:?}, got {:?} {:?}",
                    self.spec.schema, f.name, f.dtype, f.shape, t.dtype, t.shape
                )));
            }
            if let Some(old) = prior
                && t.shape != old[i].shape
            {
                return Err(rejected(format!(
                    "bundle {:?} field {:?} changed shape from {:?} to {:?}, preserve the bound extents",
                    self.spec.schema, f.name, old[i].shape, t.shape
                )));
            }
            t.try_as_host_bytes()?;
        }
        Ok(())
    }

    // Validate every result before retaining any. Detach views and aliases
    // from the EP workspace, sibling fields, public outputs and caller feeds.
    pub(super) fn retain(
        &self,
        fields: Vec<Tensor>,
        prior: Option<&[Tensor]>,
    ) -> Result<StateValue> {
        self.check(fields.iter(), prior)?;
        if prior.is_none() {
            bind_symbols(&self.spec, &fields, &mut HashMap::new())?;
        }
        let fields = fields
            .into_iter()
            .map(Tensor::into_owned_host_contiguous)
            .collect::<std::result::Result<Box<[_]>, _>>()?;
        Ok(StateValue::from_bundle(self.clone(), fields))
    }
}

// Use the receiving graph's symbols. The owner may have been initialized
// by another component whose symbol IDs are unrelated.
pub(super) fn bind_symbols(
    spec: &BundleSpec,
    values: &[Tensor],
    symbols: &mut HashMap<SymbolId, usize>,
) -> Result<()> {
    for (field, t) in spec.fields.iter().zip(values) {
        for (axis, (&dim, &extent)) in field.shape.iter().zip(&t.shape).enumerate() {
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
