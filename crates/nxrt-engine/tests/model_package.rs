use std::path::{Path, PathBuf};

use nxrt_engine::{Engine, EngineConfig};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model-package-cpu")
}

#[test]
fn native_loads_model_package_directory() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&fixture(), EngineConfig::default())?;
    let mut request =
        nxrt_engine::GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(vec![2, 4, 3]));
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.max_new_tokens = 3;
    let expected = engine.generate(request.clone())?.token_ids;
    assert_eq!(expected.len(), 3);
    let mut overflow = request.clone();
    overflow.prompt = nxrt_engine::GeneratePrompt::TokenIds(vec![2; 17]);
    let capped = engine.generate(overflow)?;
    assert_eq!(capped.finish_reason, nxrt_engine::FinishReason::Length);
    assert!(capped.token_ids.is_empty());
    assert_eq!(engine.generate(request)?.token_ids, expected);
    Ok(())
}

#[path = "common/reference.rs"]
mod reference;

#[test]
#[ignore = "requires real ORT"]
fn fixed_cache_package_matches_stock_ort() -> anyhow::Result<()> {
    let mut engine = Engine::from_dir(&fixture(), EngineConfig::default())?;
    let mut oracle = reference::Oracle::open(&fixture())?;
    for ids in [vec![2, 4, 3], vec![2, 4, 3, 5], vec![2, 7], vec![2; 14]] {
        let mut request =
            nxrt_engine::GenerateRequest::new(nxrt_engine::GeneratePrompt::TokenIds(ids));
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        request.options.max_new_tokens = 2;
        let expected = oracle.greedy(request.prompt.clone(), 2, |_| Ok(()))?;
        assert_eq!(engine.generate(request)?.token_ids.as_slice(), expected);
    }
    Ok(())
}
