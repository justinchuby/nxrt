//! Graph-only selection over portable archive members.
use std::io::{Read, Seek};

use super::{archive::PackageArchive, *};

impl Manifest {
    fn member(&self, base: &str, reference: &str) -> Result<String, PackageError> {
        let path = self.portable_reference(reference)?;
        // References are validated UTF-8 with no backslashes. ZIP always uses '/'.
        let relative = path.to_string_lossy().replace('\\', "/");
        Ok(if base.is_empty() || reference.starts_with("sha256:") {
            relative
        } else {
            format!("{base}/{relative}")
        })
    }
}

impl<R: Read + Seek> PackageArchive<R> {
    fn document<T: for<'de> Deserialize<'de>>(
        &mut self,
        name: &str,
        limit: u64,
    ) -> Result<T, PackageError> {
        let bytes = self.read(name, limit.min(MAX_JSON_BYTES))?;
        serde_json::from_slice(&bytes).map_err(|source| PackageError::Json {
            path: name.into(),
            source,
        })
    }

    /// Resolve one graph member without fetching its bytes or optional assets.
    /// The limit applies independently to each selected JSON document.
    pub fn select_graph(
        &mut self,
        component: Option<&str>,
        request: &SelectionRequest,
        limit: u64,
    ) -> Result<String, PackageError> {
        let manifest: Manifest = self.document(MANIFEST_FILE, limit)?;
        manifest.validate_index()?;
        let name = match component {
            Some(name) => name,
            None => manifest.model_component_name()?,
        };
        let component = manifest.component(name, |reference| {
            let mut member = manifest.member("", reference)?;
            if !self.contains(&member) {
                member = manifest.member(&member, COMPONENT_FILE)?;
            }
            self.document(&member, limit)
        })?;
        let (name, variant) = component.select_variant(request)?;
        let base = manifest.member("", &variant.variant_directory)?;
        let executor = variant.executor(name, |reference| {
            self.document(&manifest.member(&base, reference)?, limit)
        })?;
        let graph = manifest.member(&base, &executor.model_file)?;
        if !self.contains(&graph) {
            return Err(PackageError::Invalid(format!(
                "missing model_file member '{graph}' for variant '{name}'"
            )));
        }
        Ok(graph)
    }
}
