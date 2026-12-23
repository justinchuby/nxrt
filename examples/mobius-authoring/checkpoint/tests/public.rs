use std::{
    collections::BTreeMap,
    fs,
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, WeightRef};
use nxrt_loader::{Model, WeightStore, encoder::encode_model_with_external_data};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_mobius::{
    assembly::ModelAssembly,
    builder::Limits,
    component::{ComponentArtifact, LinearWeights, TensorBinding},
    import_host::{
        API_VERSION, AdapterError, Descriptor, HostLimits, ImportContext, ImportHost, Schema,
        Selection, SourceImporter, ValidatedInput,
    },
    models::dense::{
        AttentionDefinition, DenseDefinition, DenseLayerDefinition, DenseWeights,
        FeedForwardWeights, FinishDefinition, NormalizationKind, NormalizationWeights,
        PositionEncoding, ResidualKind,
    },
    nn::Activation,
};
use onnx_transformers_importer::{
    ArchitectureResolvers, CheckpointTensors, ImportOptions, import_checkpoint_with_resolvers,
};
use serde::Deserialize;
use serde_json::json;

const SCHEMA: Schema = Schema {
    id: "org.example.toy-checkpoint",
    revision: NonZeroU32::MIN,
};
const LIMITS: HostLimits = HostLimits {
    source_bytes: 64,
    probe_bytes: 8,
    spec_bytes: 16,
    graph: Limits {
        max_nodes: 100,
        max_inline_bytes: 1024,
    },
    asset_bytes: 0,
    metadata_bytes: 4096,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model_type: String,
    nxrt_config_revision: NonZeroU32,
    width: usize,
    vocab: usize,
    dtype: String,
}

fn resolve(config: &[u8], tensors: CheckpointTensors<'_>) -> Result<DenseDefinition> {
    let c: Config = serde_json::from_slice(config).context("read toy v1 config")?;
    ensure!(
        c.model_type == "example_toy" && c.nxrt_config_revision == NonZeroU32::MIN,
        "use example_toy config revision 1"
    );
    ensure!(
        c.dtype == "float32",
        "the fixture requires explicitly declared float32 storage"
    );
    let mut bindings = BTreeMap::new();
    for (name, shape) in [
        ("token_table", vec![c.vocab, c.width]),
        ("rms_scale", vec![c.width]),
        ("ffn_up", vec![c.width, c.width]),
        ("ffn_down", vec![c.width, c.width]),
    ] {
        let facts = tensors
            .get(name)
            .with_context(|| format!("restore missing tensor {name:?}"))?;
        ensure!(
            facts.shape == shape && facts.dtype == DataType::Float32,
            "restore float32 tensor {name:?} with shape {shape:?}"
        );
        bindings.insert(
            name.into(),
            TensorBinding {
                name: name.into(),
                storage_dtype: facts.dtype,
                storage_shape: shape.clone(),
                logical_shape: shape,
                packed_format: None,
            },
        );
    }
    Ok(toy_definition(c, bindings))
}

fn toy_definition(c: Config, bindings: BTreeMap<String, TensorBinding>) -> DenseDefinition {
    let linear = |name: &str| LinearWeights {
        weight: name.into(),
        bias: None,
        scale: None,
    };
    DenseDefinition {
        attention_softcap: None,
        final_softcap: None,
        normalization: NormalizationKind::Rms,
        embedding_gain: 1.,
        residual_gain: 1.,
        logits_gain: 1.,
        activation: Activation::Relu,
        hidden: c.width,
        max_sequence_length: 16,
        declared_input_vocab: Some(c.vocab),
        epsilon: 1e-5,
        position: PositionEncoding::None,
        attention_scale: None,
        weights: DenseWeights {
            embedding: "token_table".into(),
            output_norm: NormalizationWeights::Affine {
                scale: "rms_scale".into(),
                bias: None,
            },
            output: linear("token_table"),
        },
        layers: vec![DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: AttentionDefinition::Absent,
            finish: FinishDefinition::FeedForward {
                weights: Box::new(FeedForwardWeights::Plain {
                    up: linear("ffn_up"),
                    down: linear("ffn_down"),
                }),
                norm: None,
                post_norm: None,
                declared_width: Some(c.width),
            },
        }],
        tensors: bindings,
    }
}

#[derive(Debug, Default)]
struct Admission(Arc<AtomicUsize>);

#[derive(Debug)]
struct Lease(Arc<AtomicUsize>);

impl Drop for Lease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl ExternalMappingAdmission for Admission {
    fn reserve(&self, _: &Path, _: u64) -> Result<Box<dyn ExternalMappingLease>, AdapterError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Lease(self.0.clone())))
    }
}

#[derive(Debug)]
struct Revoked;

impl ExternalMappingAdmission for Revoked {
    fn reserve(&self, _: &Path, _: u64) -> Result<Box<dyn ExternalMappingLease>, AdapterError> {
        Err("checkpoint mapping permission was revoked; re-admit the original source".into())
    }
}

struct ToyConvention {
    checkpoint: PathBuf,
    owner: Arc<Admission>,
    resolvers: ArchitectureResolvers,
}

impl SourceImporter<WeightStore> for ToyConvention {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: SCHEMA.id,
            api: API_VERSION,
            implementation: "1.0.0",
            input: SCHEMA,
            required_semantics: &[],
        }
    }

    fn probe(&self, prefix: &[u8]) -> bool {
        prefix == b"ACME-TOY"
    }

    fn import(
        &self,
        input: ValidatedInput<'_>,
        context: &mut ImportContext<'_, WeightStore>,
    ) -> Result<ModelAssembly<WeightStore>, AdapterError> {
        if input.bytes() != b"ACME-TOY\ncheckpoint-v1\n" {
            return Err("restore the v1 checkpoint manifest".into());
        }
        let imported = import_checkpoint_with_resolvers(
            &self.checkpoint,
            self.owner.clone(),
            ImportOptions {
                graph_limits: context.build_context().limits().graph,
                ..Default::default()
            },
            &self.resolvers,
        )?;
        Ok(ModelAssembly::new(
            "toy",
            ComponentArtifact::from_graph(imported.model.graph),
            imported.weights,
        ))
    }
}

fn fixture(root: &Path) {
    let header = [
        (
            "token_table",
            json!({"dtype":"F32","shape":[3,2],"data_offsets":[0,24]}),
        ),
        (
            "rms_scale",
            json!({"dtype":"F32","shape":[2],"data_offsets":[24,32]}),
        ),
        (
            "ffn_up",
            json!({"dtype":"F32","shape":[2,2],"data_offsets":[32,48]}),
        ),
        (
            "ffn_down",
            json!({"dtype":"F32","shape":[2,2],"data_offsets":[48,64]}),
        ),
    ]
    .into_iter()
    .collect::<BTreeMap<_, _>>();
    let mut header = serde_json::to_vec(&header).unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(
        [
            1_f32, 0., 0., 1., 1., 1., 1., 1., 1., 0., 0., 1., 0.25, 0., 0., 0.25,
        ]
        .into_iter()
        .flat_map(f32::to_le_bytes),
    );
    fs::write(root.join("model.safetensors"), bytes).unwrap();
    config(root, 1);
}

fn config(root: &Path, revision: u32) {
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type":"example_toy", "nxrt_config_revision":revision, "width":2, "vocab":3, "dtype":"float32"
        }))
        .unwrap(),
    )
    .unwrap();
}

#[test]
fn independent_checkpoint_convention_keeps_original_weight_owner() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path());
    let owner = Arc::new(Admission::default());
    let mut resolvers = ArchitectureResolvers::default();
    assert!(
        resolvers
            .register("llama", NonZeroU32::MIN, resolve)
            .is_err()
    );
    resolvers
        .register("example_toy", NonZeroU32::MIN, resolve)
        .unwrap();
    assert!(
        resolvers
            .register("example_toy", NonZeroU32::MIN, resolve)
            .is_err()
    );
    let mut host = ImportHost::new(LIMITS);
    host.register_importer(ToyConvention {
        checkpoint: root.path().into(),
        owner: owner.clone(),
        resolvers,
    })
    .unwrap();
    let source = b"ACME-TOY\ncheckpoint-v1\n";
    let cancel = AtomicBool::new(false);
    let imported = host
        .import(source, SCHEMA, Selection::Auto, &[], &cancel)
        .unwrap();
    drop(host);
    let component = imported.artifact.single().unwrap();
    let graph = component.component().graph();
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().values().any(|node| node.op_type == "Gemm"));
    let original = graph
        .initializers()
        .values()
        .filter(|weight| matches!(weight, WeightRef::External { .. }))
        .count();
    assert_eq!(original, 4);
    assert_eq!(owner.0.load(Ordering::SeqCst), 1);
    let package = PathBuf::from(std::env::var_os("MOBIUS_CONFORMANCE_ARTIFACTS").unwrap())
        .join("portable-checkpoint");
    fs::create_dir(&package).unwrap();
    let locations = graph
        .initializers()
        .values()
        .filter_map(|weight| component.weights().external_backing_location(weight))
        .map(|(path, _, _)| (path, "weights.safetensors".into()))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(locations.len(), 1);
    let source = root.path().join("model.safetensors");
    let copy = package.join("weights.safetensors");
    fs::copy(&source, &copy).unwrap();
    assert_eq!(fs::read(&source).unwrap(), fs::read(&copy).unwrap());
    let bytes = encode_model_with_external_data(
        &Model::new(graph).with_weights(component.weights()),
        &locations,
    )
    .unwrap();
    fs::write(package.join("model.onnx"), bytes).unwrap();
    drop(imported);
    assert_eq!(owner.0.load(Ordering::SeqCst), 0);
    root.close().unwrap();
}

#[test]
fn resolver_refuses_wrong_revision_and_releases_bad_bindings() {
    let root = tempfile::tempdir().unwrap();
    fixture(root.path());
    let owner = Arc::new(Admission::default());
    let mut resolvers = ArchitectureResolvers::default();
    resolvers
        .register("example_toy", NonZeroU32::MIN, |bytes, tensors| {
            let mut bad = resolve(bytes, tensors)?;
            bad.tensors.get_mut("token_table").unwrap().storage_shape[0] += 1;
            Ok(bad)
        })
        .unwrap();
    config(root.path(), 2);
    let error = import_checkpoint_with_resolvers(
        root.path(),
        owner.clone(),
        Default::default(),
        &resolvers,
    )
    .err()
    .unwrap();
    assert!(format!("{error:#}").contains("config revision 2"));
    config(root.path(), 1);
    let error = import_checkpoint_with_resolvers(
        root.path(),
        owner.clone(),
        Default::default(),
        &resolvers,
    )
    .err()
    .unwrap();
    assert!(format!("{error:#}").contains("disagrees with original SafeTensors"));
    assert_eq!(owner.0.load(Ordering::SeqCst), 0);

    let error = import_checkpoint_with_resolvers(
        root.path(),
        Arc::new(Revoked),
        Default::default(),
        &resolvers,
    )
    .err()
    .unwrap();
    assert!(format!("{error:#}").contains("checkpoint mapping permission was revoked"));
}

/// A caller owns the audio / token fusion, graph IO and feedback. No importer
/// registration, model-family hook or execution dependency is involved.
#[test]
fn compose_audio_conditioned_decoder_with_typed_feedback() -> Result<()> {
    use nxrt_loader::{KeyedWeightFile, bind_graph_keyed_weights};
    use nxrt_mobius::{
        builder::{GraphBuilder, Module, Parameter},
        models::{dense, embedding::TokenEmbedding},
    };

    let root = tempfile::tempdir()?;
    fixture(root.path());
    let source = root.path().join("model.safetensors");
    let config: Config = serde_json::from_slice(&fs::read(root.path().join("config.json"))?)?;
    let bindings = [
        ("token_table", vec![3, 2]),
        ("rms_scale", vec![2]),
        ("ffn_up", vec![2, 2]),
        ("ffn_down", vec![2, 2]),
    ]
    .into_iter()
    .map(|(name, shape)| {
        (
            name.into(),
            TensorBinding {
                name: name.into(),
                storage_dtype: DataType::Float32,
                storage_shape: shape.clone(),
                logical_shape: shape,
                packed_format: None,
            },
        )
    })
    .collect();
    let mut definition = toy_definition(config, bindings);
    let lookup = TokenEmbedding::new(Parameter::new(definition.tensors["token_table"].clone()))?;
    // The original identity matrix is tied across Q, K, V, output and FFN.
    let projection = LinearWeights {
        weight: "ffn_up".into(),
        bias: None,
        scale: None,
    };
    definition.layers[0].attention =
        AttentionDefinition::Causal(Box::new(dense::CausalAttentionDefinition {
            qkv_clip: None,
            norm: None,
            post_norm: None,
            qkv: dense::QkvWeights::Separate {
                query: projection.clone(),
                key: projection.clone(),
                value: projection.clone(),
            },
            output: projection,
            query_key_norm: dense::QueryKeyNorm::None,
            mask: dense::CausalMaskPolicy::AppendOrder { window: None },
            query_heads: 1,
            kv_heads: 1,
            rotary_width: None,
            declared_key_width: Some(2),
            declared_value_width: Some(2),
        }));
    let decoder = dense::DenseDecoder::new(dense::resolve(definition, 1, 4)?, 4096)?;
    let module = decoder.lower(16.try_into()?)?;
    let mut graph = GraphBuilder::new(LIMITS.graph);
    let tokens = graph.symbol("tokens")?;
    let past = graph.symbol("past")?;
    let ids = graph.input("tokens", DataType::Int64, vec![1.into(), tokens])?;
    let audio = graph.input(
        "audio_features",
        DataType::Float32,
        vec![1.into(), tokens, 2.into()],
    )?;
    let positions = graph.input("positions", DataType::Int64, vec![1.into(), tokens])?;
    let mut caches = Vec::new();
    for spec in module.cache_specs(1.into()) {
        let (layer, geometry) = spec?;
        caches.push(graph.kv_input(&format!("attention.{layer}"), layer, geometry, past)?);
    }
    let words = lookup.forward(&mut graph.ops(), ids)?;
    let embeddings = graph.ops().add(&words, &audio)?;
    let result = module.forward(
        &mut graph.ops(),
        dense::DenseInputs {
            embeddings,
            positions,
            caches: caches.clone(),
            position_history: None,
        },
    )?;
    graph.output("logits", &result.logits)?;
    assert_eq!(caches.len(), result.caches.len());
    for (input, next) in caches.iter().zip(&result.caches) {
        graph.kv_output(input, next)?;
    }

    let owner = Arc::new(Admission::default());
    let (component, weights) = graph.finish_component()?.bind_weights(|graph| {
        bind_graph_keyed_weights(
            graph,
            &[KeyedWeightFile::safetensors(&source)],
            Some(owner.clone()),
            &Default::default(),
        )
        .context("bind audio-conditioned model to the original checkpoint")
    })?;
    let model = ModelAssembly::new("audio_decoder", component, weights).finish()?;
    let entry = model.single().unwrap();
    let groups = entry.component().state_groups();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].ports.len(), 2);
    let graph = entry.component().graph();
    let package = PathBuf::from(std::env::var_os("MOBIUS_CONFORMANCE_ARTIFACTS").unwrap())
        .join("audio-decoder");
    fs::create_dir(&package)?;
    let locations = graph
        .initializers()
        .values()
        .filter_map(|weight| entry.weights().external_backing_location(weight))
        .map(|(path, _, _)| (path, "weights.safetensors".into()))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(locations.len(), 1);
    fs::copy(&source, package.join("weights.safetensors"))?;
    assert_eq!(
        fs::read(&source)?,
        fs::read(package.join("weights.safetensors"))?
    );
    fs::write(
        package.join("model.onnx"),
        encode_model_with_external_data(
            &Model::new(graph).with_weights(entry.weights()),
            &locations,
        )?,
    )?;
    drop(model);
    assert_eq!(owner.0.load(Ordering::SeqCst), 0);
    root.close()?;
    Ok(())
}
