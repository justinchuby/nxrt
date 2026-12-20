//! CPU smoke coverage for the scoring harness used by the CUDA divergence locks.
#[path = "common/scored.rs"]
mod scored;

#[test]
#[ignore = "requires real ORT"]
fn stock_ort_and_native_score_the_same_greedy_rows() -> anyhow::Result<()> {
    let fixture =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
    let mut request = nxrt_engine::GenerateRequest::new("hello world".to_owned());
    request.options.max_new_tokens = 4;
    request.options.greedy = true;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    request.options.top_logprobs = Some(8);
    let ort = scored::generate(&fixture, None, request.clone())?;
    let native = scored::generate(
        &fixture,
        Some(nxrt_engine::NativeDecodeDevice::Cpu),
        request,
    )?;
    assert_eq!(native.token_ids, ort.token_ids);
    assert_eq!(native.top.len(), 4);
    assert_eq!(ort.top.len(), 4);
    for (a, b) in native.top.iter().zip(&ort.top) {
        assert_eq!(a.len(), 8);
        assert_eq!(b.len(), 8);
        for ((i, x), (j, y)) in a.iter().zip(b) {
            assert_eq!(i, j);
            assert!((x - y).abs() < 1e-5, "token {i}: {x} vs {y}");
        }
    }
    Ok(())
}
