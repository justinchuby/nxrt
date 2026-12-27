//! Select a source graph and optional prepared payload from portable members.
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

    fn component_member(
        &self,
        manifest: &Manifest,
        reference: &str,
    ) -> Result<String, PackageError> {
        let member = manifest.member("", reference)?;
        if self.contains(&member) {
            Ok(member)
        } else {
            manifest.member(&member, COMPONENT_FILE)
        }
    }

    /// Resolve one graph member without fetching its bytes or optional assets.
    /// The limit applies independently to each selected JSON document.
    pub fn select_graph_index(
        &mut self,
        component: Option<&str>,
        request: &SelectionRequest,
        limit: u64,
    ) -> Result<ArchiveGraphIndex, PackageError> {
        let manifest: Manifest = self.document(MANIFEST_FILE, limit)?;
        manifest.validate_index()?;
        let name = match component {
            Some(name) => name,
            None => manifest.model_component_name()?,
        };
        let component = manifest.component(name, |reference| {
            self.document(&self.component_member(&manifest, reference)?, limit)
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
        Ok(ArchiveGraphIndex {
            model: graph,
            variant: name.to_owned(),
            base,
            executor,
            manifest,
        })
    }

    /// Publish a warmed execution artifact alongside its original portable graph.
    /// Supply a fresh, empty sink distinct from the immutable input. Discard the
    /// sink on error and authenticate the new distribution before release.
    /// The host owns target identity and must exclude runtime handles and state.
    ///
    /// An exact target or member collision is an error. Only the selected
    /// component and executor are inlined when originally external. Other
    /// variants keep their references. All source members except the regenerated
    /// manifest are streamed through CRC verification, including unused members.
    pub fn repack_with_prepared<W: std::io::Write + Seek>(
        &mut self,
        sink: W,
        component: &str,
        variant: &str,
        artifact: &PreparedArtifact,
        payload: &[u8],
    ) -> Result<W, PackageError> {
        artifact.target.validate()?;
        if payload.is_empty() || artifact.file.starts_with("sha256:") {
            return Err(PackageError::Invalid(
                "supply a nonempty prepared payload and a new variant-relative file".into(),
            ));
        }
        let selected = self.select_graph_index(
            Some(component),
            &SelectionRequest::named(variant),
            MAX_JSON_BYTES,
        )?;
        if selected
            .executor
            .prepared_artifacts(variant)?
            .iter()
            .any(|item| item.target == artifact.target)
        {
            return Err(PackageError::Invalid(format!(
                "variant {variant:?} already has this prepared_v1 target, use a distinct profile or rebuild from the source package"
            )));
        }
        let member = selected.manifest.member(&selected.base, &artifact.file)?;
        // Keep unknown provider fields and the order of unselected variants.
        // Copy on write so an external/shared executor stays unchanged.
        let mut manifest: Value = self.document(MANIFEST_FILE, MAX_JSON_BYTES)?;
        let malformed = || {
            PackageError::Invalid(format!(
                "expected JSON objects for {component:?} variant {variant:?}, check the component and executor documents"
            ))
        };
        let component_doc = manifest
            .get_mut("components")
            .and_then(|c| c.get_mut(component))
            .ok_or_else(malformed)?;
        if let Some(reference) = component_doc.as_str() {
            let path = self.component_member(&selected.manifest, reference)?;
            *component_doc = self.document(&path, MAX_JSON_BYTES)?;
        }
        let entries = component_doc
            .get_mut("variants")
            .and_then(|v| v.get_mut(variant))
            .and_then(|v| v.get_mut("executor_info"))
            .and_then(Value::as_object_mut)
            .ok_or_else(malformed)?;
        let namespace = Variant::executor_key(entries, variant)?;
        let executor = entries.get_mut(namespace).ok_or_else(malformed)?;
        if let Some(reference) = executor.as_str() {
            let path = selected.manifest.member(&selected.base, reference)?;
            *executor = self.document(&path, MAX_JSON_BYTES)?;
        }
        let json_error = |source| PackageError::Json {
            path: MANIFEST_FILE.into(),
            source,
        };
        let index = executor
            .as_object_mut()
            .ok_or_else(malformed)?
            .entry("prepared_v1")
            .or_insert_with(|| Value::Array(Vec::new()));
        index
            .as_array_mut()
            .ok_or_else(malformed)?
            .push(serde_json::to_value(artifact).map_err(json_error)?);
        let updated = serde_json::to_vec(&manifest).map_err(json_error)?;
        if updated.len() as u64 > MAX_JSON_BYTES {
            return Err(PackageError::Invalid(format!(
                "updated manifest exceeds {MAX_JSON_BYTES} bytes, reduce the selected component's inline metadata"
            )));
        }
        // Inlining can push a previously external document past the parser's
        // nesting limit. Reject an unreadable index before writing anything.
        let _: Manifest = serde_json::from_slice(&updated).map_err(json_error)?;
        self.write_prepared(sink, &updated, &member, payload)
    }
}

/// One archive variant. Use the same immutable member source for the model,
/// external data and any prepared payload.
pub struct ArchiveGraphIndex {
    model: String,
    base: String,
    variant: String,
    executor: ExecutorInfo,
    manifest: Manifest,
}

impl ArchiveGraphIndex {
    pub fn model_member(&self) -> &str {
        &self.model
    }

    /// Read at most one matched member. Supply the original archive's checked
    /// read operation, then independently authorize the returned bytes.
    pub fn load_prepared(
        &self,
        target: &PreparedTarget,
        byte_limit: u64,
        read: impl FnOnce(&str, u64) -> Result<Vec<u8>, PackageError>,
        approve: impl FnOnce(&PreparedTarget, &[u8]) -> bool,
    ) -> Result<PreparedSelection, PackageError> {
        self.executor.load_prepared(
            &self.variant,
            target,
            byte_limit,
            |file| read(&self.manifest.member(&self.base, file)?, byte_limit),
            approve,
        )
    }
}
