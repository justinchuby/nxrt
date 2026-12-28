//! Select a source graph and optional prepared payload from portable members.
use std::{
    fs::File,
    io::{self, Read, Seek},
};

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
        parse_document(name, &bytes)
    }

    // A shared external executor can be inlined once per selected variant.
    // Bound that expansion before constructing the complete output document.
    fn inline_document(&mut self, path: &str, remaining: &mut u64) -> Result<Value, PackageError> {
        let bytes = self.read(path, *remaining).map_err(|error| PackageError::Invalid(format!(
            "cannot inline {path:?} with {remaining} bytes left in the shared JSON budget, check the source or reduce inline metadata: {error}"
        )))?;
        *remaining -= bytes.len() as u64;
        parse_document(path, &bytes)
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
        let manifest = if let Some(shared) = self.shared_manifest(limit) {
            shared
        } else {
            let parsed: Manifest = self.document(MANIFEST_FILE, limit)?;
            parsed.validate_index()?;
            let shared = std::sync::Arc::new(parsed);
            self.manifest = std::sync::Arc::downgrade(&shared);
            shared
        };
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
            prepared: Default::default(),
            model: graph,
            variant: name.to_owned(),
            base,
            executor,
            manifest,
        })
    }

    /// Stream warmed artifacts and the portable source into one new archive.
    /// Supply a fresh, empty sink distinct from the immutable input. Discard the
    /// sink on error and authenticate the new distribution before release.
    /// The host owns target identity and must exclude runtime handles and state.
    ///
    /// Targets must be unique per variant. Only identical prepared payloads
    /// within one variant may share an exact member name.
    /// Validate the whole index before reading payloads. Emit new profiles in
    /// file order and stream original members once through CRC verification.
    /// The sum of inlined external JSON inputs and the final manifest each
    /// have an independent [`MAX_JSON_BYTES`] limit.
    pub fn repack_with_prepared<'a, W: std::io::Write + Seek, S: Read>(
        &mut self,
        sink: W,
        exports: impl IntoIterator<Item = PreparedExport<'a, S>>,
    ) -> Result<W, PackageError> {
        let mut groups = BTreeMap::new();
        for export in exports {
            export.artifact.target.validate()?;
            if export.length == 0 || export.artifact.file.starts_with("sha256:") {
                return Err(PackageError::Invalid(format!(
                    "prepared file {:?} requires a nonempty payload and a variant-relative path",
                    export.artifact.file
                )));
            }
            groups
                .entry((export.component, export.variant))
                .or_insert_with(Vec::new)
                .push(export);
        }
        if groups.is_empty() {
            return Err(PackageError::Invalid(
                "supply at least one prepared export to repack".into(),
            ));
        }

        let json_error = |source| PackageError::Json {
            path: MANIFEST_FILE.into(),
            source,
        };
        let mut manifest: Value = self.document(MANIFEST_FILE, MAX_JSON_BYTES)?;
        let mut additions = BTreeMap::new();
        let mut remaining = MAX_JSON_BYTES;
        for ((component, variant), mut group) in groups {
            let selected = self.select_graph_index(
                Some(component),
                &SelectionRequest::named(variant),
                MAX_JSON_BYTES,
            )?;
            let existing = selected.executor.prepared_artifacts(variant)?;
            let mut targets: std::collections::HashSet<_> =
                existing.iter().map(|a| &a.target).collect();
            let index = self.prepared_index(&mut manifest, &selected, component, &mut remaining)?;
            let prior_files: std::collections::HashSet<_> =
                existing.iter().map(|a| a.file.as_str()).collect();
            let mut members = BTreeMap::new();
            group.sort_unstable_by_key(|e| (&e.artifact.file, &e.artifact.target));
            for export in group {
                let artifact = export.artifact;
                if !targets.insert(&artifact.target) {
                    return Err(PackageError::Invalid(format!(
                        "component {component:?} variant {variant:?} already has this prepared_v1 target for {:?}, use a distinct profile or rebuild from the source package",
                        artifact.file
                    )));
                }
                index.push(serde_json::to_value(artifact).map_err(json_error)?);
                let (length, readers) = members
                    .entry(artifact.file.as_str())
                    .or_insert_with(|| (export.length, Vec::new()));
                if export.length != *length {
                    return Err(PackageError::Invalid(format!(
                        "prepared file {:?} has lengths {length} and {}, use distinct paths for different payloads",
                        artifact.file, export.length
                    )));
                }
                readers.push(export.source);
            }
            for (file, payload) in members {
                let member = selected.manifest.member(&selected.base, file)?;
                if additions.contains_key(&member)
                    || member == selected.model_member()
                    || (self.contains(&member) && !prior_files.contains(file))
                {
                    return Err(PackageError::Invalid(format!(
                        "colliding ZIP member {member:?}, share only prepared files in the same variant"
                    )));
                }
                additions.insert(member, payload);
            }
        }
        let updated = serde_json::to_vec(&manifest).map_err(json_error)?;
        if updated.len() as u64 > MAX_JSON_BYTES {
            return Err(PackageError::Invalid(format!(
                "updated manifest exceeds {MAX_JSON_BYTES} bytes, reduce the selected component's inline metadata"
            )));
        }
        // Inlining can push a previously external document past the parser's
        // nesting limit. Reject an unreadable index before writing anything.
        let _: Manifest = serde_json::from_slice(&updated).map_err(json_error)?;
        self.write_prepared(sink, &updated, additions)
    }

    // Inline only selected documents so shared executors stay unchanged.
    // Preserve unknown provider fields and the order of unselected variants.
    fn prepared_index<'doc>(
        &mut self,
        manifest: &'doc mut Value,
        selected: &ArchiveGraphIndex,
        component: &str,
        remaining: &mut u64,
    ) -> Result<&'doc mut Vec<Value>, PackageError> {
        let variant = selected.variant.as_str();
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
            *component_doc = self.inline_document(&path, remaining)?;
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
            *executor = self.inline_document(&path, remaining)?;
        }
        let index = executor
            .as_object_mut()
            .ok_or_else(malformed)?
            .entry("prepared_v1")
            .or_insert_with(|| Value::Array(Vec::new()));
        index.as_array_mut().ok_or_else(malformed)
    }
}

/// One archive variant. Use the same immutable member source for the model,
/// external data and any prepared payload.
pub struct ArchiveGraphIndex {
    prepared: prepared::PreparedCache,
    model: String,
    base: String,
    variant: String,
    executor: ExecutorInfo,
    manifest: std::sync::Arc<Manifest>,
}

impl ArchiveGraphIndex {
    pub fn model_member(&self) -> &str {
        &self.model
    }

    /// Candidate graphs for this profile, without opening payloads.
    /// A candidate still requires an exact target and host approval.
    pub fn prepared_candidates(
        &self,
        profile: &PreparedProfile,
    ) -> Result<PreparedCandidates<'_>, PackageError> {
        self.prepared_index()?.candidates(profile)
    }

    fn prepared_index(&self) -> Result<&prepared::PreparedIndex, PackageError> {
        self.prepared.get(&self.executor, &self.variant)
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
        self.prepared_index()?.load_prepared(
            &self.variant,
            target,
            byte_limit,
            |file| read(&self.manifest.member(&self.base, file)?, byte_limit),
            approve,
        )
    }

    /// Stage a matched member in a fresh private read/write file. Supply the
    /// original archive's bounded, CRC-checked copy operation. Discard failed
    /// staging files. Approval runs after copying and before returning the file.
    pub fn stage_prepared(
        &self,
        target: &PreparedTarget,
        byte_limit: u64,
        create: impl FnOnce() -> io::Result<File>,
        copy: impl FnOnce(&str, u64, &mut File) -> Result<u64, PackageError>,
        approve: impl FnOnce(&PreparedTarget, &mut dyn Read) -> io::Result<bool>,
    ) -> Result<PreparedSelection<File>, PackageError> {
        self.prepared_index()?.stage_prepared(
            &self.variant,
            target,
            byte_limit,
            create,
            |name, out| copy(&self.manifest.member(&self.base, name)?, byte_limit, out),
            approve,
        )
    }
}

fn parse_document<T: for<'de> Deserialize<'de>>(
    name: &str,
    bytes: &[u8],
) -> Result<T, PackageError> {
    serde_json::from_slice(bytes).map_err(|source| PackageError::Json {
        path: name.into(),
        source,
    })
}
