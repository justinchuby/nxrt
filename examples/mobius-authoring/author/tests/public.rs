use std::{
    error::Error,
    fs,
    num::NonZeroU32,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use nxrt_ir::{
    DataType, Graph, Node, NodeId, TensorBytes, WeightRef, graph_rewrite::InitializerResolver,
    static_shape,
};
use nxrt_loader::{Model, WeightStore, encode_model};
use nxrt_metadata::extensions::{ExtensionId, ExtensionSurface};
use nxrt_mobius::{
    assembly::ModelAssembly,
    builder::{GraphBuilder, Limits, Module, OpBuilder, Value},
    component::ComponentArtifact,
    import_host::{
        API_VERSION, AdapterError, BuildContext, Descriptor, HostError, HostLimits, ImportContext,
        ImportHost, ModelFactory, RequiredSemantic, Schema, Selection, SourceImporter,
        ValidatedInput,
    },
    nn::Activation,
};
use onnx_torch_importer::{ImportOptions, extensions::TorchLowerings};

struct Blend;

impl Module for Blend {
    type Inputs = (Value, Value);
    type Outputs = Value;

    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        (gate, up): Self::Inputs,
    ) -> nxrt_mobius::Result<Value> {
        let activated = Activation::Silu.forward(op, gate.clone())?;
        let mixed = op.mul(&activated, &up)?;
        op.add(&mixed, &gate)
    }
}

const SCHEMA: Schema = Schema {
    id: "org.example.blend-source",
    revision: NonZeroU32::MIN,
};
const SPEC: Schema = Schema {
    id: "org.example.blend-spec",
    revision: NonZeroU32::MIN,
};
const HINT: &[u8] = b"BLEND\x02";
const FACTORY: &str = "org.example.blend-factory";
const LIMITS: HostLimits = HostLimits {
    source_bytes: 64,
    probe_bytes: 5,
    spec_bytes: 16,
    graph: Limits {
        max_nodes: 16,
        max_inline_bytes: 32,
    },
    asset_bytes: 16,
    metadata_bytes: 1024,
};

fn descriptor(id: &'static str, input: Schema) -> Descriptor {
    Descriptor {
        id,
        input,
        api: API_VERSION,
        implementation: "1.0.0",
        required_semantics: &[],
    }
}

struct BlendFactory;

impl ModelFactory<WeightStore> for BlendFactory {
    fn descriptor(&self) -> Descriptor {
        descriptor(FACTORY, SPEC)
    }

    fn build(
        &self,
        spec: ValidatedInput<'_>,
        context: &BuildContext<'_>,
    ) -> Result<ModelAssembly<WeightStore>, AdapterError> {
        let &[2] = spec.bytes() else {
            return Err("unsupported Blend width; encode width 2".into());
        };
        let mut graph = GraphBuilder::new(context.limits().graph);
        let gate = graph.input("gate", DataType::Float32, static_shape([2]))?;
        let up = graph.input("up", DataType::Float32, static_shape([2]))?;
        let result = Blend.forward(&mut graph.ops(), (gate, up))?;
        graph.output("blend", &result)?;
        Ok(ModelAssembly::new(
            "blend",
            ComponentArtifact::from_graph(graph.finish()?),
            Arc::new(WeightStore::new()),
        ))
    }
}

struct Recipe {
    descriptor: Descriptor,
    spec: Schema,
}

impl SourceImporter<WeightStore> for Recipe {
    fn descriptor(&self) -> Descriptor {
        self.descriptor
    }

    fn probe(&self, header: &[u8]) -> bool {
        assert!(header.len() <= LIMITS.probe_bytes);
        header == b"BLEND"
    }

    fn import(
        &self,
        source: ValidatedInput<'_>,
        context: &mut ImportContext<'_, WeightStore>,
    ) -> Result<ModelAssembly<WeightStore>, AdapterError> {
        let spec = source
            .bytes()
            .strip_prefix(b"BLEND")
            .ok_or("restore the Blend header before loading its model spec")?;
        Ok(context.build_model(FACTORY, self.spec, spec)?)
    }
}

fn host() -> ImportHost<WeightStore> {
    let mut host = ImportHost::new(LIMITS);
    host.register_factory(BlendFactory).unwrap();
    host.register_importer(Recipe {
        descriptor: descriptor("org.example.blend", SCHEMA),
        spec: SPEC,
    })
    .unwrap();
    host
}

fn artifact(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os("MOBIUS_CONFORMANCE_ARTIFACTS").unwrap()).join(name)
}

#[test]
fn custom_module_and_host_factory_write_portable_onnx() {
    let mut factories = ImportHost::new(LIMITS);
    factories.register_factory(BlendFactory).unwrap();
    let (built, descriptor) = factories
        .build_model(FACTORY, SPEC, &[2], &[], &AtomicBool::new(false))
        .unwrap();
    assert_eq!(descriptor.id, FACTORY);
    assert!(built.single().is_some());

    let imported = host()
        .import(
            HINT,
            SCHEMA,
            Selection::Auto,
            b"example-v1",
            &AtomicBool::new(false),
        )
        .unwrap();
    assert_eq!(imported.provenance.importer.id, "org.example.blend");
    assert_eq!(imported.provenance.factories[0].input, SPEC);
    assert_eq!(imported.provenance.semantic_options, b"example-v1");
    assert!(imported.artifact.metadata().is_none());
    let component = imported.artifact.single().unwrap();
    let graph = component.component().graph();
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().values().all(|node| node.is_default_domain()));
    assert_eq!(graph.nodes().len(), 3);
    fs::write(
        artifact("blend.onnx"),
        encode_model(&Model::new(graph).with_weights(component.weights())).unwrap(),
    )
    .unwrap();
}

#[test]
fn selection_preserves_claims_and_original_errors() {
    let mut host = host();
    let cancel = AtomicBool::new(false);
    let run = |host: &ImportHost<WeightStore>, bytes: &[u8], selection| {
        host.import(bytes, SCHEMA, selection, &[], &cancel)
            .err()
            .unwrap()
    };
    assert!(
        run(&host, b"mismatch", Selection::Auto)
            .to_string()
            .contains("no importer")
    );
    let err = run(&host, b"mismatch", Selection::Explicit("org.example.blend"));
    assert_eq!(
        err.source().unwrap().to_string(),
        "restore the Blend header before loading its model spec"
    );
    let err = run(&host, b"BLEND\x03", Selection::Auto);
    assert!(err.to_string().contains("unsupported Blend width"));
    let newer = Schema {
        revision: NonZeroU32::new(2).unwrap(),
        ..SCHEMA
    };
    host.register_importer(Recipe {
        descriptor: descriptor("org.example.blend-v2", newer),
        spec: SPEC,
    })
    .unwrap();
    assert!(
        host.import(HINT, SCHEMA, Selection::Auto, &[], &cancel)
            .is_ok()
    );
    host.register_importer(Recipe {
        descriptor: descriptor("org.example.blend-alt", SCHEMA),
        spec: SPEC,
    })
    .unwrap();
    assert!(
        run(&host, HINT, Selection::Auto)
            .to_string()
            .contains("ambiguous")
    );
    assert!(
        host.import(
            HINT,
            SCHEMA,
            Selection::Explicit("org.example.blend"),
            &[],
            &cancel
        )
        .is_ok()
    );
}

#[test]
fn registration_and_admission_reject_invalid_contracts() {
    let mut host = host();
    let cancel = AtomicBool::new(false);
    assert!(
        host.register_factory(BlendFactory)
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    let mut desc = descriptor("org.example.wrong-api", SCHEMA);
    desc.api += 1;
    assert!(
        host.register_importer(Recipe {
            descriptor: desc,
            spec: SPEC
        })
        .unwrap_err()
        .to_string()
        .contains("requires import API")
    );
    let wrong = Schema {
        revision: NonZeroU32::new(2).unwrap(),
        ..SCHEMA
    };
    assert!(
        host.import(HINT, wrong, Selection::Auto, &[], &cancel)
            .err()
            .unwrap()
            .to_string()
            .contains("revision 2")
    );
    let wrong_spec = Schema {
        id: "org.example.unrelated-spec",
        ..SPEC
    };
    host.register_importer(Recipe {
        descriptor: descriptor("org.example.wrong-spec", SCHEMA),
        spec: wrong_spec,
    })
    .unwrap();
    let error = host
        .import(
            HINT,
            SCHEMA,
            Selection::Explicit("org.example.wrong-spec"),
            &[],
            &cancel,
        )
        .err()
        .unwrap();
    assert!(error.to_string().contains("unrelated-spec"));
    assert!(
        host.import(&[0; 65], SCHEMA, Selection::Auto, &[], &cancel)
            .err()
            .unwrap()
            .to_string()
            .contains("source size 65")
    );
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(matches!(
        host.import(HINT, SCHEMA, Selection::Auto, &[], &cancel),
        Err(HostError::Cancelled)
    ));

    let cancel = AtomicBool::new(false);
    const REQUIRED_SEMANTICS: &[RequiredSemantic] = &[RequiredSemantic {
        id: ExtensionId::new("org.example.unknown-semantics", "1"),
        surface: ExtensionSurface::ComponentContract,
    }];
    let desc = Descriptor {
        required_semantics: REQUIRED_SEMANTICS,
        ..descriptor("org.example.nonportable", SCHEMA)
    };
    host.register_importer(Recipe {
        descriptor: desc,
        spec: SPEC,
    })
    .unwrap();
    assert!(matches!(
        host.import(HINT, SCHEMA, Selection::Explicit(desc.id), &[], &cancel),
        Err(HostError::Semantic(_))
    ));
}

#[test]
fn custom_pt2_lowering_writes_standard_onnx() {
    let mut registry = TorchLowerings::default();
    registry.register_pure("external.gate.default", NonZeroU32::MIN, |ops, inputs| {
        let [gate, up] = inputs else {
            return Err(nxrt_mobius::MobiusError::InvalidArgument(
                "external.gate.default takes exactly two tensors; restore the exported signature".into(),
            ));
        };
        let gate = ops.silu(gate.value.clone())?;
        Ok(vec![ops.mul(&gate, &up.value)?])
    }).unwrap();
    let imported = registry
        .import_bytes(
            &fs::read(artifact("tensor-gate.pt2")).unwrap(),
            &ImportOptions {
                optimize: false,
                ..Default::default()
            },
            NonZeroU32::MIN,
        )
        .unwrap();
    assert!(
        imported
            .graph
            .nodes()
            .values()
            .all(|node| node.is_default_domain())
    );
    assert!(imported.inference_metadata.is_none());
    imported.write_onnx(artifact("gate.onnx")).unwrap();
}

struct ProvisionalOwner {
    drops: Arc<AtomicUsize>,
    bytes: Option<TensorBytes>,
    may_retain: bool,
}

impl Drop for ProvisionalOwner {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl InitializerResolver for ProvisionalOwner {
    fn bytes<'a>(&'a self, _: &'a WeightRef) -> Option<&'a [u8]> {
        self.bytes.as_deref()
    }

    fn retained_bytes(&self, _: &WeightRef) -> Option<TensorBytes> {
        if self.may_retain {
            self.bytes.clone()
        } else {
            None
        }
    }
}

struct Provisional {
    drops: Arc<AtomicUsize>,
    cancel: Arc<AtomicBool>,
}

impl SourceImporter<ProvisionalOwner> for Provisional {
    fn descriptor(&self) -> Descriptor {
        descriptor("org.example.provisional", SCHEMA)
    }

    fn probe(&self, _: &[u8]) -> bool {
        true
    }

    fn import(
        &self,
        source: ValidatedInput<'_>,
        _: &mut ImportContext<'_, ProvisionalOwner>,
    ) -> Result<ModelAssembly<ProvisionalOwner>, AdapterError> {
        let mut graph = Graph::new();
        graph.set_opset_import("", 29);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([1]));
        let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
        let selection = source.bytes();
        let owner = ProvisionalOwner {
            drops: self.drops.clone(),
            bytes: matches!(selection, b"borrow-only" | b"retained")
                .then(|| TensorBytes::from(1_f32.to_le_bytes().to_vec())),
            may_retain: selection == b"retained",
        };
        match selection {
            b"missing" | b"borrow-only" | b"retained" => graph.set_initializer(
                input,
                WeightRef::External {
                    path: "provisional.bin".into(),
                    offset: 0,
                    length: 4,
                    dtype: DataType::Float32,
                    dims: vec![1],
                },
            ),
            b"budget" | b"custom-domain" | b"unknown-standard" => graph.add_input(input),
            b"cancel" => {
                graph.add_input(input);
                self.cancel.store(true, Ordering::Relaxed);
            }
            _ => return Err("select a declared source variant for this fixture".into()),
        }
        let mut node = Node::new(
            NodeId(0),
            if selection == b"unknown-standard" {
                "FakeStandardOperator"
            } else {
                "Identity"
            },
            vec![Some(input)],
            vec![output],
        );
        if selection == b"custom-domain" {
            graph.set_opset_import("org.example.device", 1);
            node.set_domain("org.example.device");
        }
        graph.insert_node(node);
        graph.add_output(output);
        Ok(ModelAssembly::new(
            "provisional",
            ComponentArtifact::from_graph(graph),
            Arc::new(owner),
        ))
    }
}

#[test]
fn rejected_assemblies_release_provisional_owners() {
    let drops = Arc::new(AtomicUsize::new(0));
    let cancel = Arc::new(AtomicBool::new(false));
    let make_host = |limits| {
        let mut host = ImportHost::new(limits);
        host.register_importer(Provisional {
            drops: drops.clone(),
            cancel: cancel.clone(),
        })
        .unwrap();
        host
    };
    let host = make_host(LIMITS);
    let budget = make_host(HostLimits {
        graph: Limits {
            max_nodes: 0,
            max_inline_bytes: 0,
        },
        ..LIMITS
    });
    let reject = |bytes| {
        host.import(bytes, SCHEMA, Selection::Auto, &[], &cancel)
            .err()
            .unwrap()
    };
    assert!(reject(b"missing").to_string().contains("immutable window"));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    let denied = reject(b"borrow-only").to_string();
    assert!(denied.contains("provisional.bin") && denied.contains("offset 0, length 4"));
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    let valid = host
        .import(b"retained", SCHEMA, Selection::Auto, &[], &cancel)
        .unwrap();
    let component = valid.artifact.single().unwrap();
    let weight = component
        .component()
        .graph()
        .initializers()
        .values()
        .next()
        .unwrap();
    assert_eq!(
        component.weights().bytes(weight),
        Some(1_f32.to_le_bytes().as_slice())
    );
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    drop(valid);
    assert_eq!(drops.load(Ordering::SeqCst), 3);
    let rejected = budget
        .import(b"budget", SCHEMA, Selection::Auto, &[], &cancel)
        .err()
        .unwrap();
    assert!(rejected.to_string().contains("graph nodes"));
    assert!(matches!(reject(b"cancel"), HostError::Cancelled));
    assert_eq!(drops.load(Ordering::SeqCst), 5);
    cancel.store(false, Ordering::Relaxed);
    assert!(
        reject(b"custom-domain")
            .to_string()
            .contains("outside the portable host's standard ONNX operator set")
    );
    assert!(
        reject(b"unknown-standard")
            .to_string()
            .contains("FakeStandardOperator")
    );
    assert_eq!(drops.load(Ordering::SeqCst), 7);
}

#[test]
fn kv_component_emits_portable_and_explicit_variants() -> Result<(), Box<dyn Error>> {
    use nxrt_mobius::state::{KvSpec, StateEncoding};
    use std::num::NonZeroUsize;
    for (name, encoding) in [
        ("feedback.onnx", StateEncoding::Portable),
        ("feedback-state.onnx", StateEncoding::ExperimentalV1),
    ] {
        let mut g = GraphBuilder::new(Limits {
            max_nodes: 8,
            max_inline_bytes: 0,
        });
        let p = g.symbol("prior")?;
        let past = g.kv_input(
            "history",
            0,
            KvSpec {
                batch: 1.into(),
                heads: NonZeroUsize::MIN,
                key_width: NonZeroUsize::MIN,
                value_width: NonZeroUsize::MIN,
                capacity: NonZeroUsize::new(2).unwrap(),
            },
            p,
        )?;
        let mut input = |name| g.input(name, DataType::Float32, vec![1.into(); 4]);
        let q = input("query")?;
        let k = input("key")?;
        let v = input("value")?;
        let next = g.ops().kv_append(&past, &k, &v)?;
        let y = g.ops().kv_attention(&q, &next, None)?;
        g.output("result", &y)?;
        g.kv_output(&past, &next)?;
        let component = g.finish_component_with_encoding(encoding)?;
        let graph = component.graph();
        assert_eq!(graph.opset_import(""), Some(29));
        assert_eq!(
            graph.opset_import("pkg.nxrt.state"),
            matches!(encoding, StateEncoding::ExperimentalV1).then_some(1)
        );
        fs::write(artifact(name), encode_model(&Model::new(graph))?)?;
    }
    Ok(())
}
