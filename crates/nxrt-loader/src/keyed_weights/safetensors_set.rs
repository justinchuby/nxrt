use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

use super::{KeyedTensorMetadata, KeyedWeightFile, safetensors_header_end, safetensors_index};
use crate::{AdmittedWeightSource, ExternalMappingAdmission, LoaderError, OpenedWeightSource};

/// A caller-resolved SafeTensors layout. An indexed layout assigns each key to
/// exactly one portable, root-relative member name.
pub enum SafeTensorsLayout<'a> {
    Single(&'a str),
    Indexed(&'a BTreeMap<String, String>),
    /// Use the index to declare all members and keys, but resolve ownership
    /// from the validated headers. The observed keys must match the declared
    /// set exactly, with no duplicates across members.
    IndexedByHeader(&'a BTreeMap<String, String>),
}

/// The exact mapped containers and validated tensor namespace used to bind a graph.
pub struct AdmittedSafeTensors {
    sources: Vec<AdmittedWeightSource>,
    tensors: BTreeMap<String, (usize, KeyedTensorMetadata)>,
}

fn invalid(detail: impl std::fmt::Display) -> LoaderError {
    LoaderError::GraphBuild(format!("SafeTensors source set: {detail}"))
}

impl AdmittedSafeTensors {
    pub fn open(
        root: &Path,
        layout: SafeTensorsLayout<'_>,
        max_shards: usize,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<Self, LoaderError> {
        let verify_index_owners = !matches!(layout, SafeTensorsLayout::IndexedByHeader(_));
        let (members, declared) = match layout {
            SafeTensorsLayout::Single(member) => (BTreeSet::from([member]), None),
            SafeTensorsLayout::IndexedByHeader(map) | SafeTensorsLayout::Indexed(map) => {
                (map.values().map(String::as_str).collect(), Some(map))
            }
        };
        if members.is_empty() || members.len() > max_shards {
            return Err(invalid(format!(
                "expected 1..={max_shards} declared shard files, found {}; restore the complete index or choose a smaller checkpoint",
                members.len()
            )));
        }
        let mut sources = Vec::new();
        let mut tensors = BTreeMap::new();
        let mut paths = BTreeSet::new();
        for member in members {
            if !member.ends_with(".safetensors") {
                return Err(invalid(format!(
                    "member {member:?} has no .safetensors extension; correct the shard filename"
                )));
            }
            let opened = OpenedWeightSource::open_confined(root, member, member)?;
            if !paths.insert(opened.path().to_path_buf()) {
                return Err(invalid(format!(
                    "shard {member:?} aliases another shard; use distinct original files in the index"
                )));
            }
            let source = opened.admit_and_map(admission.clone(), || Ok(()))?;
            let index = || {
                let bytes = source.bytes();
                let end = safetensors_header_end(bytes)?;
                let header = bytes.get(..end).ok_or_else(|| {
                    opened
                        .validation_error("truncated SafeTensors header; restore the complete file")
                })?;
                safetensors_index(header, opened.length())
            };
            for (key, tensor) in
                index().map_err(|error| opened.validation_error(error.to_string()))?
            {
                if tensors
                    .insert(key.clone(), (sources.len(), tensor))
                    .is_some()
                {
                    return Err(invalid(format!(
                        "key {key:?} is duplicated in shard {member:?}; use a checkpoint with disjoint shard keys"
                    )));
                }
            }
            sources.push(source);
        }
        if let Some(declared) = declared {
            for (key, (index, _)) in &tensors {
                let actual = sources[*index].source().logical_label();
                if declared
                    .get(key)
                    .is_none_or(|member| verify_index_owners && member != actual)
                {
                    return Err(invalid(format!(
                        "key {key:?} is stored in {actual:?}, but the index declares {:?}; restore a matching index and shards",
                        declared.get(key)
                    )));
                }
            }
            if let Some((key, member)) =
                declared.iter().find(|(key, _)| !tensors.contains_key(*key))
            {
                return Err(invalid(format!(
                    "index declares key {key:?} in {member:?}, but that tensor is missing; restore a matching index and shards"
                )));
            }
        }
        Ok(Self { sources, tensors })
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&str, &KeyedTensorMetadata)> {
        self.tensors
            .iter()
            .map(|(key, (_, tensor))| (key.as_str(), tensor))
    }

    pub fn tensor_bytes(&self, key: &str) -> Option<&[u8]> {
        let (index, tensor) = self.tensors.get(key)?;
        Some(&self.sources[*index].bytes()[tensor.offset..tensor.offset + tensor.bytes])
    }

    pub fn keyed_files(&self) -> Vec<KeyedWeightFile> {
        self.sources
            .iter()
            .cloned()
            .map(KeyedWeightFile::safetensors_source)
            .collect()
    }
}
