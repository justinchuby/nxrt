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
    pub prepared: Arc<AtomicUsize>,
    pub eager: Arc<AtomicUsize>,
    pub rebinds: Arc<AtomicUsize>,
    pub refuse_bind: Arc<AtomicUsize>,
    pub oversize: Arc<AtomicBool>,
    pub no_factory: Arc<AtomicBool>,
    pub offers: Arc<AtomicUsize>,
    pub seeds: Arc<AtomicUsize>,
    pub fail: Arc<AtomicBool>,
    pub reads: Arc<AtomicUsize>,
    pub stages: Arc<AtomicUsize>,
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
    fn prepare_movable(
        &self,
        _: &FixedBundleFeedback,
        _: FeedbackCapacity,
    ) -> EpResult<Option<Arc<dyn FixedBundleFactory>>> {
        if self.no_factory.load(Relaxed) {
            return Ok(None);
        }
        self.prepared.fetch_add(1, Relaxed);
        Ok(Some(Arc::new(self.clone())))
    }
    fn compile(
        &self,
        _: &FixedBundleFeedback,
        _: FeedbackCapacity,
    ) -> EpResult<Box<dyn FixedBundleKernel>> {
        self.eager.fetch_add(1, Relaxed);
        Ok(Box::new(self.clone()))
    }
}

struct Pair(Arc<[f32; 2]>, Counter, FeedbackFieldOrder);

impl Pair {
    fn values(&self) -> [f32; 2] {
        std::array::from_fn(|i| self.0[self.2.indices().map_or(i, |p| p[i])])
    }
}

impl FeedbackSnapshot for Pair {
    fn into_movable(self: Box<Self>) -> Option<Box<dyn FeedbackSnapshot + Send>> {
        Some(self)
    }
    fn read(&self, fields: &mut [TensorMut]) -> EpResult<()> {
        let values = self.values();
        write_dense_bytes(&mut fields[0], &values[0].to_ne_bytes())?;
        self.1.reads.fetch_add(1, Relaxed);
        if self.1.fail.swap(false, Relaxed) {
            return Err(EpError::KernelFailed("second field transfer failed".into()));
        }
        write_dense_bytes(&mut fields[1], &values[1].to_ne_bytes())
    }
}

fn scalar(t: &TensorView) -> EpResult<f32> {
    Ok(f32::from_ne_bytes(to_dense_bytes(t)?.try_into().unwrap()))
}
impl FixedBundleFactory for Counter {
    fn bind(self: Arc<Self>, capacity: FeedbackCapacity) -> EpResult<Box<dyn FixedBundleKernel>> {
        assert_eq!(
            (capacity.banks, capacity.lanes, capacity.max_buffer_bytes),
            (2, 1, 24)
        );
        let n = self.rebinds.fetch_add(1, Relaxed) + 1;
        if self.refuse_bind.load(Relaxed) == n {
            return Err(EpError::KernelFailed("pool funding refused".into()));
        }
        Ok(Box::new((*self).clone()))
    }
}

impl FixedBundleKernel for Counter {
    fn factory(&self) -> Option<Arc<dyn FixedBundleFactory>> {
        if self.no_factory.load(Relaxed) {
            return None;
        }
        Some(Arc::new(self.clone()))
    }
    fn into_movable(self: Box<Self>) -> Option<Box<dyn FixedBundleKernel + Send>> {
        Some(self)
    }
    fn storage(&self) -> FeedbackStorage {
        FeedbackStorage {
            banks: 2,
            lanes: 1,
            state_bytes: 8,
            bank_bytes: if self.oversize.load(Relaxed) { 17 } else { 16 },
            staging_bytes: 8,
        }
    }
    fn seed(&mut self, fields: &[TensorView]) -> EpResult<Box<dyn FeedbackSnapshot>> {
        self.seeds.fetch_add(1, Relaxed);
        Ok(Box::new(Pair(
            Arc::new([scalar(&fields[0])?, scalar(&fields[1])?]),
            self.clone(),
            Default::default(),
        )))
    }
    fn share_snapshot(
        &self,
        source: &dyn FeedbackSnapshot,
        order: &FeedbackFieldOrder,
    ) -> Option<Box<dyn FeedbackSnapshot>> {
        self.offers.fetch_add(1, Relaxed);
        let source = (source as &dyn std::any::Any).downcast_ref::<Pair>()?;
        if !Arc::ptr_eq(&self.seeds, &source.1.seeds) {
            return None;
        }
        Some(Box::new(Pair(
            source.0.clone(),
            self.clone(),
            order.through(&source.2, 2)?,
        )))
    }
    fn stage(
        &mut self,
        base: &dyn FeedbackSnapshot,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> EpResult<Box<dyn FeedbackSnapshot>> {
        let pair = (base as &dyn std::any::Any).downcast_ref::<Pair>().unwrap();
        self.stages.fetch_add(1, Relaxed);
        let delta = scalar(&inputs[0])?;
        let next = pair.values().map(|n| n + delta);
        write_dense_bytes(&mut outputs[0], &next[0].to_ne_bytes())?;
        Ok(Box::new(Pair(
            Arc::new(next),
            self.clone(),
            Default::default(),
        )))
    }
    fn submit(
        &mut self,
        _: &dyn FeedbackSnapshot,
        _: &[TensorView],
    ) -> EpResult<Box<dyn FeedbackSubmission>> {
        unreachable!("synchronous invocation")
    }
}
