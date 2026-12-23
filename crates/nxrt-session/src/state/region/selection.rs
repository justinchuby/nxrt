//! Fail if a provider compiles a prefix before probing the rest.
use super::*;
use nxrt_ep_api::{EpError, Result as EpResult};
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::NodeId;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Part {
    index: [NodeId; 1],
    compiled: Arc<AtomicUsize>,
    fail: bool,
}
struct Compiler {
    supports_second: bool,
}

impl StateRegion for Part {
    type Invocation<'a> = &'a Self;
    type Completion = ();
    const PROFILE: &'static str = "test/ordered";
    fn nodes(&self) -> &[NodeId] {
        &self.index
    }
    fn compiler(ep: &dyn ExecutionProvider) -> Option<&dyn StateCompiler<Self>> {
        if ep.conv_chunk_compiler().is_some() {
            Some(&Compiler {
                supports_second: true,
            })
        } else {
            Some(&Compiler {
                supports_second: false,
            })
        }
    }
    fn source<'a>(call: &'a &Self) -> &'a Self {
        call
    }
    fn validate_completion(_: &&Self, _: &()) -> EpResult<()> {
        Ok(())
    }
}
impl StateCompiler<Part> for Compiler {
    fn probe(&self, region: &Part) -> StateSupport {
        if !self.supports_second && region.index[0] == NodeId(1) {
            StateSupport::Decline("second stage unsupported")
        } else {
            StateSupport::Whole
        }
    }
    fn compile(&self, region: &Part) -> EpResult<Box<dyn StateKernel<Part>>> {
        assert!(self.supports_second, "partially accepted program compiled");
        region.compiled.fetch_add(1, Ordering::Relaxed);
        if region.fail {
            return Err(EpError::KernelFailed("second compile fault".into()));
        }
        Ok(Box::new(()))
    }
}
impl StateKernel<Part> for () {
    fn run(&self, _: &mut &Part) -> EpResult<()> {
        Ok(())
    }
}

#[test]
fn second_decline_permits_reselection_but_second_compile_failure_is_terminal() {
    let partial = CpuExecutionProvider::for_ort_plugin().unwrap();
    let complete = CpuExecutionProvider::new().unwrap();
    let compiled = Arc::new(AtomicUsize::new(0));
    let parts = |fail| -> Vec<Part> {
        [0, 1]
            .into_iter()
            .map(|i| Part {
                index: [NodeId(i)],
                compiled: compiled.clone(),
                fail: fail && i == 1,
            })
            .collect()
    };
    let valid = parts(false);
    let selection = Offer::probe(&valid, &[&partial, &complete]);
    assert_eq!(selection.declines[0].reason, "second stage unsupported");
    assert_eq!(
        selection.program.unwrap().compile_all(valid).unwrap().len(),
        2
    );
    assert_eq!(compiled.swap(0, Ordering::Relaxed), 2);
    let invalid = parts(true);
    let err = Offer::probe(&invalid, &[&complete, &complete])
        .program
        .unwrap()
        .compile_all(invalid)
        .err()
        .unwrap();
    assert!(err.to_string().contains("second compile fault"));
    assert_eq!(compiled.load(Ordering::Relaxed), 2);
}
