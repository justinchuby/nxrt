//! Host routing of managed components through the same package loader as serving.
use super::*;
use nxrt_engine::{
    ProcessorAllocationScope,
    managed::PreparedWorkflowPackage,
    native_decode::{HostPlacement, HostPlacementRun, WorkflowPlugins},
};
use nxrt_ep_api::ExecutionProvider;

#[derive(Debug, Clone, Default)]
pub(super) struct Route {
    commits: Arc<AtomicUsize>,
    reject_project: bool,
    foreign: bool,
    target: Option<&'static str>,
    dimensions: Vec<(String, usize, usize)>,
}

impl HostPlacement for Route {
    fn validate_components(&self, names: &[&str]) -> anyhow::Result<()> {
        let mut names = names.to_vec();
        names.sort_unstable();
        assert_eq!(names, ["decode", "embed", "encode", "prefill", "project"]);
        Ok(())
    }

    fn for_component(
        &self,
        name: &str,
        _: &ProcessorAllocationScope,
    ) -> anyhow::Result<Option<Arc<dyn HostPlacement>>> {
        let selected = match self.target {
            Some(target) => name == target,
            None => matches!(name, "encode" | "project"),
        };
        if !selected {
            return Ok(None);
        }
        Ok(Some(Arc::new(Self {
            reject_project: self.reject_project && name == "project",
            ..self.clone()
        })))
    }

    fn component_dimensions(&self) -> &[(String, usize, usize)] {
        &self.dimensions
    }

    fn attach(
        &self,
        cpu: Arc<dyn ExecutionProvider>,
    ) -> anyhow::Result<(Arc<dyn ExecutionProvider>, Box<dyn HostPlacementRun>)> {
        let provider: Arc<dyn ExecutionProvider> = if self.foreign {
            Arc::new(CpuExecutionProvider::new()?)
        } else {
            cpu
        };
        Ok((provider, Box::new(self.clone())))
    }
}

impl HostPlacementRun for Route {
    fn commit(&self, graph: &nxrt_ir::Graph, _: &ProcessorAllocationScope) -> anyhow::Result<()> {
        assert!(graph.num_nodes() > 0);
        self.commits.fetch_add(1, Ordering::Relaxed);
        anyhow::ensure!(!self.reject_project, "projection rejected");
        Ok(())
    }
    fn has_prefill_work(&self, _: &nxrt_ir::Graph, _: NonZeroUsize) -> anyhow::Result<bool> {
        Ok(false)
    }
    fn worker_policy(&self) -> Arc<dyn HostPlacement> {
        Arc::new(self.clone())
    }
}

fn routed(root: &Path, policy: impl HostPlacement) -> anyhow::Result<Engine> {
    let config = EngineConfig {
        host_placement: Some(Arc::new(policy)),
        ..Default::default()
    };
    let package = PreparedWorkflowPackage::discover(root, None, &config)?.unwrap();
    let group = nxrt_session::SharedWeightGroup::new("routed");
    let engine = package.into_engine_with(32.try_into()?, None, |bindings| {
        bindings.weights = Some(&group);
        let pool = bindings.paged_kv(
            nxrt_kv::LayerTensorConfig::new(1, 2),
            2.try_into()?,
            16.try_into()?,
        )?;
        bindings.kv_stores.insert("left", Arc::new(pool));
        Ok(())
    })?;
    assert!(group.active_session_count() >= 3);
    Ok(engine)
}

fn parity(policy: impl HostPlacement) -> anyhow::Result<Engine> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("source");
    fixture(&root)?;
    let (tokens, kv) = explicit(&root)?;
    let archive = dir.path().join("generate.nxrtpackage");
    pack(&root, &archive)?;
    let mut engine = routed(&archive, policy)?;
    let result = engine.generate_with_pipeline_request(input("a"))?;
    assert_eq!(result.token_ids.as_slice(), tokens);
    for (actual, expected) in engine.export_workflow_kv("a", "left")?.iter().zip(kv) {
        assert_eq!(actual.to_vec_f32(), expected.to_vec_f32());
    }
    Ok(engine)
}

#[test]
fn generation_keeps_component_reservations_until_drop() -> anyhow::Result<()> {
    let route = Route::default();
    let commits = route.commits.clone();
    let mut engine = parity(route)?;
    assert_eq!(Arc::strong_count(&commits), 3);
    engine.generate_with_pipeline_request(input("b"))?;
    assert_eq!(commits.load(Ordering::Relaxed), 2);
    drop(engine);
    assert_eq!(Arc::strong_count(&commits), 1);
    Ok(())
}

#[test]
fn generation_rejects_invalid_routes_before_publication() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    for (route, expected, attempted) in [
        (
            Route {
                foreign: true,
                ..Default::default()
            },
            "Host allocation authority",
            0,
        ),
        (
            Route {
                target: Some("prefill"),
                dimensions: vec![("x".into(), 2, 4)],
                ..Default::default()
            },
            "fixed extent 3",
            0,
        ),
        (
            Route {
                target: Some("decode"),
                ..Default::default()
            },
            "no complete tensor graph",
            0,
        ),
        (
            Route {
                reject_project: true,
                ..Default::default()
            },
            "projection rejected",
            2,
        ),
    ] {
        let commits = route.commits.clone();
        let err = routed(dir.path(), route)
            .err()
            .expect("invalid route accepted");
        assert!(format!("{err:#}").contains(expected), "{err:#}");
        assert_eq!(commits.load(Ordering::Relaxed), attempted);
        assert_eq!(Arc::strong_count(&commits), 1);
    }
    let path = dir.path().join("routes.json");
    fs::write(
        &path,
        json!({"components":{"select":{"provider":"test","library":"absent"}}}).to_string(),
    )?;
    let err = routed(dir.path(), WorkflowPlugins::from_file(&path)?)
        .err()
        .unwrap();
    assert!(
        format!("{err:#}").contains("'select' is not loaded"),
        "{err:#}"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires a trusted Drift plugin and a Metal device"]
fn generation_metal_projection_with_paged_history() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("routes.json");
    let routes = json!({
        "components": {
            "project": {
                "provider": "ml_drift",
                "registration": "ml_drift:metal",
                "library": std::env::var("NXRT_TEST_PLUGIN_PATH")?,
                "dimensions": [["features", 3, 2]]
            }
        }
    });
    fs::write(&path, routes.to_string())?;
    parity(WorkflowPlugins::from_file(&path)?)?;
    Ok(())
}
