//! Pinned ZIP access shared by standalone graph and managed workflow loaders.
//! Keep the archive immutable while any member or mapped weight is live.
use crate::{LoaderError, OnnxLoadLimits, PackageGraphs, PackageMembers, PackageRoot};
use onnx_model_package::{
    ArchiveGraphIndex, SelectionRequest,
    archive::{Limits, PackageArchive},
};
use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

pub fn is_archive_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("nxrtpackage"))
}

/// Select the manifest default graph without opening unrelated assets.
/// The returned logical model path must only be read through this scope.
pub fn default_graph(
    path: &Path,
    limits: &OnnxLoadLimits,
) -> Result<(PackageGraphs, PathBuf), LoaderError> {
    let source = Arc::new(Members::open(path)?);
    let index = source.select(
        None,
        &SelectionRequest::default(),
        limits.text_bytes.get() as u64,
    )?;
    let model = path.join(index.model_member());
    let root = PackageRoot::Members {
        label: path.into(),
        source,
    };
    Ok((PackageGraphs::new(root, None), model))
}

/// The index and all weight regions refer to the same open file.
pub struct Members {
    file: Arc<File>,
    archive: Mutex<PackageArchive<File>>,
}
impl std::fmt::Debug for Members {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Members").finish_non_exhaustive()
    }
}

fn name(path: &Path) -> std::result::Result<String, LoaderError> {
    let mut parts = Vec::new();
    for part in path.components() {
        let std::path::Component::Normal(segment) = part else {
            return Err(LoaderError::ExternalDataPath {
                path: path.display().to_string(),
                reason: "use a package-relative file name",
            });
        };
        parts.push(segment.to_str().ok_or_else(|| {
            LoaderError::GraphBuild(format!("use UTF-8 package paths, got {}", path.display()))
        })?);
    }
    Ok(parts.join("/"))
}

fn load_error(e: onnx_model_package::PackageError) -> LoaderError {
    LoaderError::GraphBuild(format!("read package member: {e}"))
}

impl Members {
    pub fn open(path: &Path) -> Result<Self, LoaderError> {
        let io = |source| LoaderError::Io {
            path: path.to_owned(),
            source,
        };
        let file = File::open(path).map_err(io)?;
        let handle = file.try_clone().map_err(io)?;
        let archive = PackageArchive::open(file, Limits::default()).map_err(load_error)?;
        Ok(Self {
            file: Arc::new(handle),
            archive: Mutex::new(archive),
        })
    }

    fn lock(
        &self,
    ) -> std::result::Result<std::sync::MutexGuard<'_, PackageArchive<File>>, LoaderError> {
        self.archive.lock().map_err(|_| {
            LoaderError::GraphBuild("package reader failed, reopen the package".into())
        })
    }

    pub fn contains(&self, path: &str) -> Result<bool, LoaderError> {
        Ok(self.lock()?.contains(path))
    }

    pub fn select(
        &self,
        component: Option<&str>,
        request: &SelectionRequest,
        limit: u64,
    ) -> Result<ArchiveGraphIndex, LoaderError> {
        self.lock()?
            .select_graph_index(component, request, limit)
            .map_err(load_error)
    }

    pub fn copy(&self, name: &str, limit: u64, file: &mut File) -> Result<u64, LoaderError> {
        self.lock()?.copy(name, limit, file).map_err(load_error)
    }
}

impl PackageMembers for Members {
    fn read(&self, path: &Path, limit: u64) -> std::result::Result<Vec<u8>, LoaderError> {
        self.lock()?.read(&name(path)?, limit).map_err(load_error)
    }

    fn stored_length(&self, path: &Path) -> std::result::Result<u64, LoaderError> {
        self.lock()?
            .stored_range_unverified_full(&name(path)?)
            .map(|r| r.end - r.start)
            .map_err(load_error)
    }

    fn verified_region(&self, path: &Path) -> std::result::Result<(Arc<File>, u64), LoaderError> {
        let name = name(path)?;
        let mut archive = self.lock()?;
        let span = archive
            .stored_range_unverified_full(&name)
            .map_err(load_error)?;
        archive.verify(&name).map_err(load_error)?;
        Ok((self.file.clone(), span.start))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_model_package::archive::PackageWriter;

    #[test]
    fn selected_graph_and_weight_stay_pinned_after_path_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.nxrtpackage");
        let limits = OnnxLoadLimits::default();
        let manifest = br#"{"schema_version":"1.0","components":{"model":{
          "component_name":"model","variants":{"default":{"variant_directory":"v",
          "executor_info":{"nxrt":{"model_file":"model.onnx.textproto"}}}}
        }}}"#;
        let graph = br#"ir_version: 11 opset_import { version: 29 }
          graph {
            name: "pinned"
            initializer { name: "W" data_type: 1 dims: 1 data_location: EXTERNAL
              external_data { key: "location" value: "weights.bin" } }
            node { input: "W" output: "Y" op_type: "Identity" }
            output { name: "Y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
          }"#;
        let write = |value: f32| {
            PackageWriter::new(File::create(&path).unwrap())
                .add_file("manifest.json", manifest.len() as u64, manifest.as_slice())
                .unwrap()
                .add_file(
                    "v/model.onnx.textproto",
                    graph.len() as u64,
                    graph.as_slice(),
                )
                .unwrap()
                .add_file("v/weights.bin", 4, value.to_le_bytes().as_slice())
                .unwrap()
                .finish()
                .unwrap();
        };
        write(2.);
        // Third member starts at 12 KiB. A loader that hands this exact offset
        // to mmap without rounding down fails on 16 KiB hosts.
        let archive = PackageArchive::open(File::open(&path).unwrap(), Limits::default()).unwrap();
        let start = archive
            .stored_range_unverified_full("v/weights.bin")
            .unwrap()
            .start;
        assert_eq!(start % 4096, 0);
        assert_ne!(start % 16384, 0);
        drop(archive);
        let (mut scope, model) = default_graph(&path, &limits).unwrap();
        std::fs::rename(&path, dir.path().join("old")).unwrap();
        write(9.);
        assert_eq!(
            scope
                .declarations(&model, &limits)
                .unwrap()
                .external_initializer_tensors,
            1
        );
        let (graph, weights) = scope.executable(&model, &[], &limits).unwrap();
        drop(scope);
        let weight = graph.initializers().values().next().unwrap();
        let mapping = weights.retained_external_mappings().next().unwrap();
        let data = weights.bytes(weight).unwrap();
        assert!(std::ptr::eq(data, mapping.bytes()));
        assert_eq!(
            weights.external_mmap_provenance(weight),
            Some((mapping.identity(), 0, 4))
        );
        assert_eq!(
            weights.retained_external_mappings().next().unwrap().bytes(),
            2f32.to_le_bytes()
        );
        let (mut next, model) = default_graph(&path, &limits).unwrap();
        let (_, weights) = next.source(&model, &[], &limits).unwrap();
        assert_eq!(
            weights.retained_external_mappings().next().unwrap().bytes(),
            9f32.to_le_bytes()
        );
    }
}
