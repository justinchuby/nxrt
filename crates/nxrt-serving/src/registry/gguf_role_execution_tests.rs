use super::*;
use crate::model_cache::{
    ModelCache,
    gguf_execution_tests::{MODEL, limits, plan, publish},
};
#[test]
fn executable_gguf_still_requires_coverage_of_new_sidecar_roles() {
    let root = tempfile::tempdir().unwrap();
    let (cache, _, _) = ModelCache::open(root.path(), limits()).unwrap();
    let files = [("model-Q8_0.gguf", MODEL)];
    let package = publish(&cache, plan(&[files[0].0], &[], &[], &files), &files);
    assert!(package.is_executable());
    let request = package
        .request()
        .clone()
        .with_sidecars(Some(vec!["eagle3".into()]))
        .unwrap();
    assert!(!package.plan().covers_request(&request));
    assert!(
        !package_satisfies_remote(&package, &request),
        "executable GGUF must still augment its actual requested artifact roles"
    );
}
