//! Immutable fixed tensor state. A binding identifies both the authorization
//! to share and the exact schema that its graph proved before execution.
use super::*;
use nxrt_ir::state::BundleSpec;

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
        self.retain(values)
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

    pub(super) fn check(&self, fields: &[Tensor]) -> Result<()> {
        self.check_count(fields.len())?;
        for (f, t) in self.spec.fields.iter().zip(fields) {
            if t.dtype != f.dtype || t.shape != f.shape {
                return Err(rejected(format!(
                    "bundle {:?} field {:?} requires {:?} {:?}, got {:?} {:?}",
                    self.spec.schema, f.name, f.dtype, f.shape, t.dtype, t.shape
                )));
            }
            t.try_as_host_bytes()?;
        }
        Ok(())
    }

    // Validate every result before retaining any. Detach views and aliases
    // from the EP workspace, sibling fields, public outputs and caller feeds.
    pub(super) fn retain(&self, fields: Vec<Tensor>) -> Result<StateValue> {
        self.check(&fields)?;
        let fields = fields
            .into_iter()
            .map(Tensor::into_owned_host_contiguous)
            .collect::<std::result::Result<Box<[_]>, _>>()?;
        Ok(StateValue::from_bundle(self.clone(), fields))
    }
}
