//! Two independent scalar sums, with an injectable second-field read failure.
use super::*;
use nxrt_ep_api::{
    TensorMut, TensorView,
    state_region::*,
    tensor::host::{to_dense_bytes, write_dense_bytes},
};
use nxrt_ir::state::FixedBundleFeedback;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

#[derive(Clone, Debug, Default)]
pub(crate) struct Counter {
    pub seeds: Arc<AtomicUsize>,
    pub fail: Arc<AtomicBool>,
}

impl Counter {
    pub fn order(&self) -> anyhow::Result<nxrt_session::ExecutionProviderOrder> {
        super::order(Fault::Fixed(self.clone()))
    }
}

impl FixedBundleCompiler for Counter {
    fn supports_exact_transfer(&self) -> bool {
        true
    }
    fn probe(&self, graph: &FixedBundleFeedback, _: FeedbackCapacity) -> StateSupport {
        assert_eq!(graph.links.len(), 2);
        StateSupport::Whole
    }
    fn compile(
        &self,
        _: &FixedBundleFeedback,
        _: FeedbackCapacity,
    ) -> EpResult<Box<dyn FixedBundleKernel>> {
        Ok(Box::new(self.clone()))
    }
}

struct Pair([f32; 2], Arc<AtomicBool>);
impl FeedbackSnapshot for Pair {
    fn into_movable(self: Box<Self>) -> Option<Box<dyn FeedbackSnapshot + Send>> {
        Some(self)
    }
    fn read(&self, fields: &mut [TensorMut]) -> EpResult<()> {
        write_dense_bytes(&mut fields[0], &self.0[0].to_ne_bytes())?;
        if self.1.swap(false, Relaxed) {
            return Err(EpError::KernelFailed("second field transfer failed".into()));
        }
        write_dense_bytes(&mut fields[1], &self.0[1].to_ne_bytes())
    }
}

fn scalar(t: &TensorView) -> EpResult<f32> {
    Ok(f32::from_ne_bytes(to_dense_bytes(t)?.try_into().unwrap()))
}
impl FixedBundleKernel for Counter {
    fn into_movable(self: Box<Self>) -> Option<Box<dyn FixedBundleKernel + Send>> {
        Some(self)
    }
    fn storage(&self) -> FeedbackStorage {
        FeedbackStorage {
            banks: 2,
            lanes: 1,
            state_bytes: 8,
            bank_bytes: 16,
            staging_bytes: 8,
        }
    }
    fn seed(&mut self, fields: &[TensorView]) -> EpResult<Box<dyn FeedbackSnapshot>> {
        self.seeds.fetch_add(1, Relaxed);
        Ok(Box::new(Pair(
            [scalar(&fields[0])?, scalar(&fields[1])?],
            self.fail.clone(),
        )))
    }
    fn stage(
        &mut self,
        base: &dyn FeedbackSnapshot,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> EpResult<Box<dyn FeedbackSnapshot>> {
        let pair = (base as &dyn std::any::Any).downcast_ref::<Pair>().unwrap();
        let delta = scalar(&inputs[0])?;
        let next = pair.0.map(|n| n + delta);
        write_dense_bytes(&mut outputs[0], &next[0].to_ne_bytes())?;
        Ok(Box::new(Pair(next, self.fail.clone())))
    }
    fn submit(
        &mut self,
        _: &dyn FeedbackSnapshot,
        _: &[TensorView],
    ) -> EpResult<Box<dyn FeedbackSubmission>> {
        unreachable!("synchronous invocation")
    }
}
