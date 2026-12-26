use std::{
    collections::BTreeMap,
    num::{NonZeroU32, NonZeroUsize},
};

use anyhow::{Context, Result, ensure};
use nxrt_loader::{AdmittedSafeTensors, KeyedTensorMetadata};
use nxrt_mobius::{
    builder::Limits,
    models::{
        decoder::{BuiltModel, TaskOptions},
        dense::DenseDefinition,
    },
};
use serde::{Deserialize, de::IgnoredAny};

use crate::{
    DecoderDefinition,
    config::Config,
    family_registry::{self, CausalPrepare},
    registry::{built_in, causal_prepare, encoder, encoder_decoder, vision_prepare},
};

type ResolveDense = dyn Fn(&[u8], CheckpointTensors<'_>) -> Result<DenseDefinition> + Send + Sync;
pub(crate) type PreparedDecoder =
    Box<dyn FnOnce(&AdmittedSafeTensors) -> Result<DecoderDefinition>>;
pub(crate) type PreparedComponentDecoder =
    Box<dyn FnOnce(&AdmittedSafeTensors, TaskOptions, Limits) -> Result<BuiltModel>>;

/// Read-only tensor directory. A resolver cannot replace the admitted owner or
/// reinterpret its storage; it supplies topology and semantic role bindings.
#[derive(Clone, Copy)]
pub struct CheckpointTensors<'a>(&'a BTreeMap<&'a str, &'a KeyedTensorMetadata>);

impl<'a> CheckpointTensors<'a> {
    pub fn iter(self) -> impl Iterator<Item = (&'a str, &'a KeyedTensorMetadata)> {
        self.0.iter().map(|(&key, &metadata)| (key, metadata))
    }

    pub fn get(self, name: &str) -> Option<&'a KeyedTensorMetadata> {
        self.0.get(name).copied()
    }
}

/// Local Transformers dense-architecture registrations. Populate before
/// sharing by immutable reference; only trusted, linked Rust code may register.
#[derive(Default)]
pub struct ArchitectureResolvers {
    handlers: BTreeMap<String, BTreeMap<NonZeroU32, Box<ResolveDense>>>,
}

impl ArchitectureResolvers {
    /// Register a `model_type` and an exact `nxrt_config_revision`. The
    /// resolver must decode its own strict schema from the bounded config bytes.
    pub fn register(
        &mut self,
        model_type: &str,
        revision: NonZeroU32,
        resolver: impl Fn(&[u8], CheckpointTensors<'_>) -> Result<DenseDefinition>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        ensure!(
            built_in(model_type).is_none()
                && !family_registry::registered(model_type)
                && !model_type.is_empty()
                && model_type
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
            "cannot register Transformers model_type {model_type:?}; use a non-built-in lowercase identifier containing letters, digits or underscores"
        );
        let revisions = self.handlers.entry(model_type.to_owned()).or_default();
        let std::collections::btree_map::Entry::Vacant(entry) = revisions.entry(revision) else {
            anyhow::bail!(
                "duplicate Transformers resolver {model_type:?} revision {revision}; register it once"
            );
        };
        entry.insert(Box::new(resolver));
        Ok(())
    }
}

#[derive(Deserialize)]
pub(super) struct Identity {
    pub model_type: String,
    nxrt_config_revision: Option<NonZeroU32>,
    #[serde(default, deserialize_with = "present")]
    auto_map: bool,
}

fn present<'de, D: serde::Deserializer<'de>>(input: D) -> Result<bool, D::Error> {
    IgnoredAny::deserialize(input).map(|_| true)
}

pub(super) struct Selected<'a>(Choice<'a>);

enum Choice<'a> {
    Prepared(PreparedDecoder),
    Component(PreparedComponentDecoder),
    Registered {
        identity: Identity,
        resolve: &'a ResolveDense,
    },
}

pub(super) fn checkpoint_identity(bytes: &[u8]) -> Result<Identity> {
    let identity: Identity = serde_json::from_slice(bytes)
        .context("read model_type and nxrt_config_revision from the original config.json")?;
    ensure!(
        !identity.auto_map,
        "config.json contains auto_map; supply a data-only checkpoint without custom code discovery"
    );
    Ok(identity)
}

pub(super) fn select<'a>(
    bytes: &[u8],
    context_limit: Option<NonZeroUsize>,
    resolvers: Option<&'a ArchitectureResolvers>,
) -> Result<Selected<'a>> {
    let identity = checkpoint_identity(bytes)?;
    if let Some(profile) = built_in(&identity.model_type) {
        let class = profile.class;
        let config: Config = serde_json::from_slice(bytes).with_context(|| {
            format!("supply a supported {class} config, without custom code or unknown fields")
        })?;
        let geometry = config
            .geometry(profile)
            .with_context(|| format!("resolve {class} config.json"))?;
        let dtype = config
            .declared_dtype()
            .with_context(|| format!("resolve {class} config.json precision"))?;
        return Ok(Selected(Choice::Prepared(Box::new(move |source| {
            super::definition(config, geometry, dtype, source)
        }))));
    }
    if let Some(prepare) = causal_prepare(&identity.model_type) {
        return Ok(Selected(match prepare {
            CausalPrepare::Dense(prepare) => Choice::Prepared(prepare(bytes, context_limit)?),
            CausalPrepare::Component(prepare) => Choice::Component(prepare(bytes, context_limit)?),
        }));
    }
    ensure!(
        encoder(&identity.model_type).is_none(),
        "model_type {:?} is a feature encoder, not a causal decoder; use import_encoder_checkpoint",
        identity.model_type
    );
    ensure!(
        encoder_decoder(&identity.model_type).is_none(),
        "model_type {:?} requires encoder and decoder graphs; use import_encoder_decoder_checkpoint",
        identity.model_type
    );
    ensure!(
        vision_prepare(&identity.model_type).is_none(),
        "model_type {:?} is a vision model, not a causal decoder; use the supported image-classification or image-feature importer",
        identity.model_type
    );
    if let Some(entry_point) = family_registry::explicit_component(&identity.model_type) {
        anyhow::bail!(
            "model_type {:?} requires a specialized component interface; use {entry_point} instead of the causal decoder importer",
            identity.model_type
        );
    }
    let handlers = resolvers
        .and_then(|registry| registry.handlers.get(&identity.model_type))
        .with_context(|| format!(
            "model_type {:?} is not supported; use a documented built-in architecture or register an explicit data-only architecture resolver",
            identity.model_type
        ))?;
    let revision = identity.nxrt_config_revision.with_context(|| {
        format!(
            "model_type {:?} requires a positive nxrt_config_revision in config.json",
            identity.model_type
        )
    })?;
    let resolve = handlers.get(&revision).with_context(|| format!(
        "model_type {:?} has no resolver for config revision {revision}; use one of {:?} or supply a matching resolver",
        identity.model_type, handlers.keys().collect::<Vec<_>>()
    ))?;
    Ok(Selected(Choice::Registered {
        identity,
        resolve: resolve.as_ref(),
    }))
}

impl Selected<'_> {
    pub(super) fn build(
        self,
        bytes: &[u8],
        source: &AdmittedSafeTensors,
        task: TaskOptions,
        limits: Limits,
    ) -> Result<BuiltModel> {
        if let Choice::Component(prepared) = self.0 {
            return prepared(source, task, limits);
        }
        super::build_dense(self.dense(bytes, source)?, task, limits)
    }

    pub(super) fn dense(
        self,
        bytes: &[u8],
        source: &AdmittedSafeTensors,
    ) -> Result<DecoderDefinition> {
        match self.0 {
            Choice::Prepared(prepared) => prepared(source),
            Choice::Component(_) => anyhow::bail!(
                "opaque KV history requires a shared dense decoder. This checkpoint has a component-specific graph. Use import_checkpoint or its dedicated importer"
            ),
            Choice::Registered { identity, resolve } => {
                bind_registered(bytes, source, &identity, resolve)
            }
        }
    }
}

fn bind_registered(
    bytes: &[u8],
    source: &AdmittedSafeTensors,
    identity: &Identity,
    resolve: &ResolveDense,
) -> Result<DecoderDefinition> {
    let lookup = source.tensors().collect::<BTreeMap<_, _>>();
    let tensors = CheckpointTensors(&lookup);
    let definition = resolve(bytes, tensors).with_context(|| {
        format!(
            "resolve Transformers model_type {:?} config revision {:?}",
            identity.model_type, identity.nxrt_config_revision
        )
    })?;
    for (key, binding) in &definition.tensors {
        let actual = lookup.get(key.as_str()).with_context(|| format!(
                "resolver bound absent SafeTensors key {key:?}; restore the checkpoint or correct its role binding"
            ))?;
        ensure!(
            binding.name == *key
                && actual.dtype == binding.storage_dtype
                && actual.shape == binding.storage_shape
                && actual.shape == binding.logical_shape
                && binding.packed_format.is_none(),
            "resolver binding {key:?} disagrees with original SafeTensors {:?} {:?}; bind the exact key, dtype and shape without packed reinterpretation",
            actual.dtype,
            actual.shape
        );
    }
    Ok(DecoderDefinition {
        model: definition,
        attention_extensions: BTreeMap::new(),
        model_extensions: Default::default(),
    })
}
