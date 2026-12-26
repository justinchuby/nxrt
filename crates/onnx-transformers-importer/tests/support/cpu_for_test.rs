use nxrt_session::CpuExecutionProvider;
use std::sync::Arc;

/// Pair a portable-pass baseline with the regular CPU compiler.
pub fn cpu_for_test(case: &str) -> Arc<CpuExecutionProvider> {
    match case {
        "none" => CpuExecutionProvider::unfused().unwrap(),
        "all" => {
            Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap())
        }
        _ => panic!("unknown CPU comparison case {case:?}"),
    }
}
