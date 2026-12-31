//! Host-owned finite tensor adapters. Packages supply data, never executable code.
use super::{ApplicationIo, TensorModel};
use anyhow::{Result, ensure};
use nxrt_metadata::MetadataExtension;
use nxrt_session::Tensor;
use std::collections::BTreeMap;

/// A trusted adapter validates its extension and root tensor ports once.
/// Serialize only public interface facts. Private bindings can use serde(skip).
pub trait TensorContract: serde::Serialize + Send + Sized + 'static {
    const ID: &'static str;
    const VERSION: u32;
    fn inspect(extension: &MetadataExtension, ports: &ApplicationIo) -> Result<Self>;
    fn prepare(self, model: TensorModel) -> Result<Box<dyn TensorExecutor>>;
}

/// Each call uses the prepared adapter and its original, inspected tensor model.
pub trait TensorExecutor {
    fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> Result<Vec<Tensor>>;
}

pub(super) type Prepare = Box<dyn FnOnce(TensorModel) -> Result<Box<dyn TensorExecutor>> + Send>;
pub(super) type Inspect =
    fn(&MetadataExtension, &ApplicationIo) -> Result<(serde_json::Value, Prepare)>;

/// Explicit per-host registrations. No shared mutable state or package-driven loading.
#[derive(Default)]
pub struct TensorRegistry {
    pub(super) entries: BTreeMap<(&'static str, u32), Inspect>,
}

impl TensorRegistry {
    pub fn register<C: TensorContract>(&mut self) -> Result<()> {
        let id = C::ID;
        ensure!(
            nxrt_metadata::is_valid_extension_id(id)
                && !id.starts_with("nxrt.")
                && !id.starts_with("pkg.nxrt.")
                && C::VERSION > 0,
            "invalid adapter {id:?} v{}, choose a non-reserved extension name and positive revision",
            C::VERSION
        );
        let std::collections::btree_map::Entry::Vacant(slot) = self.entries.entry((id, C::VERSION))
        else {
            anyhow::bail!(
                "duplicate tensor adapter {id} v{}, register one implementation per revision",
                C::VERSION
            )
        };
        slot.insert(|extension, ports| {
            ensure!(
                extension.version == C::VERSION.to_string(),
                "declared version {:?}, select a registered {id} adapter for that exact revision",
                extension.version,
                id = C::ID
            );
            let proof = C::inspect(extension, ports)?;
            Ok((
                serde_json::to_value(&proof)?,
                Box::new(move |model| proof.prepare(model)),
            ))
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Serialize)]
    struct Invalid<const CASE: usize>;
    impl<const CASE: usize> TensorContract for Invalid<CASE> {
        const ID: &'static str = [
            "invalid",
            "nxrt.tensor",
            "pkg.nxrt.classification",
            "org.example",
        ][CASE];
        const VERSION: u32 = if CASE == 3 { 0 } else { 1 };
        fn inspect(_: &MetadataExtension, _: &ApplicationIo) -> Result<Self> {
            unreachable!()
        }
        fn prepare(self, _: TensorModel) -> Result<Box<dyn TensorExecutor>> {
            unreachable!()
        }
    }

    #[test]
    fn reject_malformed_reserved_and_unversioned_adapters() {
        let mut registry = TensorRegistry::default();
        assert!(registry.register::<Invalid<0>>().is_err());
        assert!(registry.register::<Invalid<1>>().is_err());
        assert!(registry.register::<Invalid<2>>().is_err());
        assert!(registry.register::<Invalid<3>>().is_err());
        assert!(registry.entries.is_empty());
    }
}
