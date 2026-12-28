use serde::{
    Deserializer,
    de::{MapAccess, Visitor},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

use super::{KeyedTensorMetadata, KeyedWeightFile, safetensors_header_end, safetensors_index};
use crate::{AdmittedWeightSource, ExternalMappingAdmission, LoaderError, OpenedWeightSource};

/// Deserialize the weight_map field of a SafeTensors index without silently
/// replacing duplicate tensor names.
pub fn deserialize_safetensors_weight_map<'de, D: Deserializer<'de>>(
    input: D,
) -> Result<BTreeMap<String, String>, D::Error> {
    struct Weights;
    impl<'de> Visitor<'de> for Weights {
        type Value = BTreeMap<String, String>;
        fn expecting(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            out.write_str("an object mapping each tensor key once to its original shard filename")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
            let mut keys = BTreeMap::new();
            while let Some((key, value)) = entries.next_entry::<String, String>()? {
                if keys.contains_key(&key) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate weight_map key {key:?}; restore the original index"
                    )));
                }
                keys.insert(key, value);
            }
            Ok(keys)
        }
    }
    input.deserialize_map(Weights)
}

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

/// A validated tensor namespace tied to the exact sources used for inspection.
pub struct SafeTensorsSet<S> {
    sources: Vec<S>,
    tensors: BTreeMap<String, (usize, KeyedTensorMetadata)>,
}

fn invalid(detail: impl std::fmt::Display) -> LoaderError {
    LoaderError::GraphBuild(format!("SafeTensors source set: {detail}"))
}

/// Header-only inventory with retained, unmapped source handles.
pub type InspectedSafeTensors = SafeTensorsSet<OpenedWeightSource>;
/// Mapped containers used to bind a graph.
pub type AdmittedSafeTensors = SafeTensorsSet<AdmittedWeightSource>;

impl InspectedSafeTensors {
    /// Validate all tensor ranges without admitting or reading payload bytes.
    /// The byte limit covers the combined headers including length prefixes.
    pub fn inspect(
        root: &Path,
        layout: SafeTensorsLayout<'_>,
        max_shards: usize,
        mut header_budget: usize,
    ) -> Result<Self, LoaderError> {
        Self::collect(root, layout, max_shards, |opened| {
            let mut prefix = [0; 8];
            opened.read_header(&mut prefix)?;
            let end = safetensors_header_end(&prefix)?;
            if end as u64 > opened.length() {
                return Err(opened
                    .validation_error("truncated SafeTensors header; restore the complete file"));
            }
            header_budget = header_budget.checked_sub(end).ok_or_else(|| {
                opened.validation_error(format!(
                    "SafeTensors header needs {end} bytes with {header_budget} remaining; check the index or increase the header budget"
                ))
            })?;
            let mut header = vec![0; end];
            opened.read_header(&mut header)?;
            let tensors = safetensors_index(&header, opened.length())?;
            Ok((opened, tensors))
        })
    }

    /// Compose independently inspected checkpoints without reopening either
    /// source. Member names are local to their roots, tensor keys must be
    /// disjoint. The caller applies inspection limits per checkpoint.
    pub fn join_disjoint(mut self, other: Self) -> Result<Self, LoaderError> {
        let base = self.sources.len();
        for (key, (index, tensor)) in other.tensors {
            match self.tensors.entry(key) {
                std::collections::btree_map::Entry::Vacant(slot) => {
                    slot.insert((base + index, tensor));
                }
                std::collections::btree_map::Entry::Occupied(slot) => {
                    return Err(invalid(format!(
                        "duplicate tensor key {:?} across checkpoints, use disjoint tensor names",
                        slot.key()
                    )));
                }
            }
        }
        self.sources.extend(other.sources);
        Ok(self)
    }

    /// Map the inspected handles, never a replacement at the same path.
    pub fn admit(
        self,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<AdmittedSafeTensors, LoaderError> {
        let sources = self
            .sources
            .into_iter()
            .map(|source| {
                source.verify_unchanged()?;
                source.admit_and_map(admission.clone(), || Ok(()))
            })
            .collect::<Result<_, _>>()?;
        Ok(AdmittedSafeTensors {
            sources,
            tensors: self.tensors,
        })
    }
}

impl<S> SafeTensorsSet<S> {
    pub fn sources(&self) -> &[S] {
        &self.sources
    }

    fn collect(
        root: &Path,
        layout: SafeTensorsLayout<'_>,
        max_shards: usize,
        mut read: impl FnMut(
            OpenedWeightSource,
        ) -> Result<(S, BTreeMap<String, KeyedTensorMetadata>), LoaderError>,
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
        let mut labels = Vec::new();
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
            let (source, index) = read(opened)?;
            labels.push(member);
            for (key, tensor) in index {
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
                let actual = labels[*index];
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
}

impl AdmittedSafeTensors {
    pub fn open(
        root: &Path,
        layout: SafeTensorsLayout<'_>,
        max_shards: usize,
        admission: Arc<dyn ExternalMappingAdmission>,
    ) -> Result<Self, LoaderError> {
        Self::collect(root, layout, max_shards, |opened| {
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
            let tensors = index().map_err(|error| opened.validation_error(error.to_string()))?;
            Ok((source, tensors))
        })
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
