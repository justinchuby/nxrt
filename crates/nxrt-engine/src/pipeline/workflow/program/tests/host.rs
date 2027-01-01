use super::*;
use crate::application::{ApplicationModel, Argument, TensorEntry};
use nxrt_mobius::{assembly::ModelAssembly, component::ComponentArtifact};
use nxrt_model_io::{ModelFormat, WeightExport, program};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

const ID: &str = "org.example.offset@1";
fn declaration() -> Result<CheckedDocument> {
    let text=CLASSIFY.replace("components:\n", "components:\n  shift: {host: org.example.offset@1, parameters: {amount: 3}}\n")
        .replace("      - emit: {value: predictions", "      - invoke:\n          component: shift\n          inputs: {source: predictions}\n          outputs: {result: shifted}\n      - emit: {value: shifted");
    Ok(parse(&text, Limits::default())?)
}
#[derive(Default, Clone)]
struct Offset {
    resolved: Arc<AtomicUsize>,
    prepared: Arc<AtomicUsize>,
    calls: Arc<AtomicUsize>,
    cancellations: Arc<AtomicUsize>,
}
impl StepProvider for Offset {
    fn resolve(&self, params: &Parameters) -> Outcome<StepCandidate> {
        self.resolved.fetch_add(1, SeqCst);
        if params.len() != 1 || params.get("amount").and_then(|x| x.as_i64()) != Some(3) {
            return Err(Issue::Invalid("supply amount 3".into()));
        }
        let ty = tensor_type(DataType::Float32, &static_shape([1, 4]))?;
        let counters = self.clone();
        Ok(StepCandidate {
            signature: Signature {
                inputs: [("source".into(), ty.clone())].into(),
                outputs: [("result".into(), ty)].into(),
                ..Default::default()
            },
            prepare: Box::new(move |_| {
                counters.prepared.fetch_add(1, SeqCst);
                Ok(Box::new(counters.clone()))
            }),
        })
    }
}
impl PreparedStep for Offset {
    fn invoke(
        &self,
        alloc: &HostTensorAllocator,
        inputs: &[(&str, &Tensor)],
        cancelled: &dyn Fn() -> bool,
    ) -> Result<StepCompletion> {
        self.calls.fetch_add(1, SeqCst);
        if cancelled() {
            self.cancellations.fetch_add(1, SeqCst);
            bail!("offset cancelled");
        }
        assert_eq!(inputs[0].0, "source");
        let values = inputs[0]
            .1
            .to_vec_f32()
            .into_iter()
            .map(|x| x + 3.)
            .collect::<Vec<_>>();
        Ok(StepCompletion::Ready(vec![
            alloc.from_f32(&[1, 4], &values)?,
        ]))
    }
}

#[test]
fn direct_and_reopened_share_step_rules_and_reject_stale_handles() -> Result<()> {
    let provider = Arc::new(Offset::default());
    let mut config = crate::EngineConfig::default();
    let registry = &mut config.workflow_steps;
    assert!(registry.register("unversioned", provider.clone()).is_err());
    registry.register(ID, provider.clone())?;
    assert!(registry.register(ID, provider.clone()).is_err());
    let doc = declaration()?;
    let bindings = registry.resolve(&doc);
    let product = ModelAssembly::new(
        "score",
        ComponentArtifact::from_graph(model_graph("MatMul")?),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program_in(doc, &bindings)?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("mixed");
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let entry = || TensorEntry::Program("predict".into());
    let missing = ApplicationModel::open_tensors(&path, Default::default(), entry())
        .err()
        .unwrap();
    assert!(format!("{missing:#}").contains(ID), "{missing:#}");
    let mut direct = ApplicationModel::from_product(&product, config.clone(), None)?;
    let mut reopened = ApplicationModel::open_tensors(&path, config.clone(), entry())?;
    let run = |app: &mut ApplicationModel| {
        let arg = Argument::Tensor(Tensor::from_f32(&[1, 16], &[2.; 16]).unwrap());
        app.run([("features".into(), arg)].into())
    };
    assert_eq!(provider.prepared.load(SeqCst), 2);
    let resolved = provider.resolved.load(SeqCst);
    for _ in 0..4 {
        for app in [&mut direct, &mut reopened] {
            assert_eq!(run(app)?["scores"].to_vec_f32(), [35.; 4]);
        }
    }
    assert_eq!(provider.resolved.load(SeqCst), resolved);
    assert_eq!(provider.prepared.load(SeqCst), 2);
    assert!(config.workflow_steps.revoke(ID));
    config.workflow_steps.register(ID, provider.clone())?;
    for app in [&mut direct, &mut reopened] {
        assert!(format!("{:#}", run(app).err().unwrap()).contains("revoked"));
    }
    assert_eq!(provider.calls.load(SeqCst), 8);
    Ok(())
}

#[test]
fn registering_after_assembly_enables_a_direct_projection() -> Result<()> {
    let product = ModelAssembly::new(
        "score",
        ComponentArtifact::from_graph(model_graph("MatMul")?),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program(declaration()?)?;
    assert!(product.metadata().unwrap().projection("classify").is_err());
    let mut config = crate::EngineConfig::default();
    config
        .workflow_steps
        .register(ID, Arc::new(Offset::default()))?;
    let mut model = ApplicationModel::from_product(
        &product,
        config,
        Some(TensorEntry::Projection("classify".into())),
    )?;
    let arg = Argument::Tensor(Tensor::from_f32(&[1, 16], &[1.; 16])?);
    assert_eq!(
        model.run([("sample".into(), arg)].into())?["confidence"].to_vec_f32(),
        [19.; 4]
    );
    Ok(())
}

#[test]
fn cancellation_and_revocation_during_invocation_do_not_publish() -> Result<()> {
    let provider = Arc::new(Offset::default());
    let mut registry = StepRegistry::default();
    registry.register(ID, provider.clone())?;
    let doc = declaration()?;
    let session = graph("MatMul")?;
    let allocator = session.host_tensor_allocator()?;
    let mut runtime = registry.resolve(&doc).bind(
        doc,
        [("graphs/classifier.onnx".into(), session)].into(),
        Names::new(),
        Names::new(),
        allocator,
    )?;
    let args = || {
        [(
            "features".into(),
            Tensor::from_f32(&[1, 16], &[1.; 16]).unwrap(),
        )]
        .into()
    };
    assert!(runtime.run("predict", args(), BUDGET, &|| true).is_err());
    assert_eq!(provider.calls.load(SeqCst), 0);
    let registry = std::cell::RefCell::new(registry);
    let result = runtime.run("predict", args(), BUDGET, &|| {
        if provider.calls.load(SeqCst) > 0 {
            registry.borrow_mut().revoke(ID);
        }
        false
    });
    assert!(format!("{:#}", result.err().unwrap()).contains("revoked"));
    assert_eq!(provider.calls.load(SeqCst), 1);
    assert_eq!(provider.cancellations.load(SeqCst), 1);
    Ok(())
}

#[test]
fn application_driver_cannot_authorize_an_identically_named_tensor_step() -> Result<()> {
    struct TextAssembly;
    impl Environment for TextAssembly {
        fn driver(&self, id: &str, _: &Interface, _: &Names<Program>) -> Outcome<()> {
            assert_eq!(id, "org.example.text.assemble@1");
            Ok(())
        }
    }
    let mut doc = declaration()?.document().clone();
    let id = "org.example.text.assemble@1";
    let Component::Host { host, .. } = doc.components.get_mut("shift").unwrap() else {
        unreachable!()
    };
    *host = id.into();
    TextAssembly.driver(id, &doc.interfaces["classify"], &doc.programs)?;
    let doc = doc.check(Limits::default())?;
    let product = ModelAssembly::new(
        "score",
        ComponentArtifact::from_graph(model_graph("MatMul")?),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program_in(doc, &TextAssembly)?;
    let problem = product.metadata().unwrap().program("predict").unwrap_err();
    assert!(
        matches!(&problem,Issue::Unavailable(detail) if detail.contains(id) && detail.contains("components.shift")),
        "{problem}"
    );
    let err = ApplicationModel::from_product(&product, Default::default(), None)
        .err()
        .unwrap();
    assert!(format!("{err:#}").contains(&problem.to_string()), "{err:#}");
    Ok(())
}

#[test]
fn inspect_declared_ports_before_binding_the_selected_projection() -> Result<()> {
    use crate::application::InspectedModel;
    let provider = Arc::new(Offset::default());
    let mut config = crate::EngineConfig::default();
    config.workflow_steps.register(ID, provider.clone())?;
    let product = ModelAssembly::new(
        "score",
        ComponentArtifact::from_graph(model_graph("MatMul")?),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program_in(
        declaration()?,
        &config.workflow_steps.resolve(&declaration()?),
    )?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("public.nxrtpackage");
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let inspect = |config| InspectedModel::inspect(&path, config);
    let unbound = inspect(Default::default())?;
    assert!(unbound.descriptors().iter().all(|d|matches!(&d.availability,crate::application::Availability::Unavailable{reason,..} if reason.contains("components.shift") && reason.contains(ID))));
    let missing = unbound.prepare_tensors(None).err().unwrap();
    assert!(format!("{missing:#}").contains(ID), "{missing:#}");
    let mut stale_config = config.clone();
    stale_config.workflow_steps = Default::default();
    stale_config.workflow_steps.register(ID, provider.clone())?;
    let stale =
        inspect(stale_config.clone())?.resolve(Some("classify"), Some(("nxrt.projection", 1)))?;
    assert!(stale_config.workflow_steps.revoke(ID));
    stale_config
        .workflow_steps
        .register(ID, Arc::new(Offset::default()))?;
    let err = stale.prepare_finite().err().unwrap();
    assert!(format!("{err:#}").contains("revoked"), "{err:#}");
    let before = provider.resolved.load(SeqCst);
    let inspected = inspect(config)?;
    assert_eq!(provider.resolved.load(SeqCst), before + 1);
    let descriptors: serde_json::Value = serde_json::from_str(&inspected.describe_json()?)?;
    assert_eq!(descriptors.as_array().unwrap().len(), 2);
    let view = &descriptors[1];
    assert_eq!(view["contract"], "nxrt.projection");
    assert_eq!(view["execution"]["workflow_io_bytes"], 80);
    let ports = &view["availability"]["io"];
    assert_eq!(
        ports["inputs"]["sample"]["shape"],
        serde_json::json!([1, 16])
    );
    assert_eq!(
        ports["outputs"]["confidence"]["shape"],
        serde_json::json!([1, 4])
    );
    assert_eq!(provider.prepared.load(SeqCst), 0);
    let selected = inspected.resolve(Some("classify"), Some(("nxrt.projection", 1)))?;
    std::fs::remove_file(path)?;
    let mut model = selected.prepare_finite()?;
    let input = Tensor::from_f32(&[1, 16], &[2.; 16])?;
    assert!(model.run(&[("features", &input)], &["scores"]).is_err());
    assert_eq!(
        model.run(&[("sample", &input)], &["confidence"])?[0].to_vec_f32(),
        [35.; 4]
    );
    assert_eq!(provider.resolved.load(SeqCst), before + 1);
    assert_eq!(provider.prepared.load(SeqCst), 1);
    Ok(())
}

#[test]
fn finite_projections_share_one_preparation_and_preserve_the_selected_scope() -> Result<()> {
    use crate::application::InspectedModel;
    let provider = Arc::new(Offset::default());
    let mut config = crate::EngineConfig::default();
    config.workflow_steps.register(ID, provider.clone())?;
    let mut doc = declaration()?.document().clone();
    doc.interfaces
        .insert("peer".into(), doc.interfaces["classify"].clone());
    let doc = doc.check(Limits::default())?;
    let steps = config.workflow_steps.resolve(&doc);
    let product = ModelAssembly::new(
        "score",
        ComponentArtifact::from_graph(model_graph("MatMul")?),
        Arc::new(nxrt_loader::WeightStore::new()),
    )
    .finish_program_in(doc, &steps)?;
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("views.nxrtpackage");
    program::write(&product, &path, ModelFormat::Binary, WeightExport::External)?;
    let prepare = |entry, contract| {
        InspectedModel::inspect(&path, config.clone())?
            .resolve(Some(entry), Some((contract, 1)))?
            .prepare_finite()
    };
    let mut model = prepare("predict", "nxrt.tensor")?;
    let input = Tensor::from_f32(&[1, 16], &[2.; 16])?;
    let args = [("sample", &input)];
    let outputs = ["confidence"];
    assert!(model.run_projection("missing", &args, &outputs).is_err());
    assert!(
        model
            .run_projection("classify", &args, &["scores"])
            .is_err()
    );
    assert!(
        model
            .run_projection("classify", &[("features", &input)], &outputs)
            .is_err()
    );
    assert_eq!(provider.calls.load(SeqCst), 0);
    for key in ["classify", "peer"] {
        assert_eq!(
            model.run_projection(key, &args, &outputs)?[0].to_vec_f32(),
            [35.; 4]
        );
        assert_eq!(
            model.run(&[("features", &input)], &["scores"])?[0].to_vec_f32(),
            [35.; 4]
        );
    }
    assert_eq!(provider.prepared.load(SeqCst), 1);
    assert_eq!(provider.calls.load(SeqCst), 4);
    let mut restricted = prepare("classify", "nxrt.projection")?;
    assert!(restricted.run_projection("peer", &args, &outputs).is_err());
    assert!(
        restricted
            .run(&[("features", &input)], &["scores"])
            .is_err()
    );
    assert_eq!(provider.calls.load(SeqCst), 4);
    assert_eq!(
        restricted.run_projection("classify", &args, &outputs)?[0].to_vec_f32(),
        [35.; 4]
    );
    Ok(())
}
