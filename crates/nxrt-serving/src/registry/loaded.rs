//! Registry ownership shared by generation engines and finite program pools.
use super::*;
use crate::{driver::program::ProgramDriver, worker::WorkerPool};

#[derive(Clone)]
pub enum LoadedModel {
    Engine(Arc<ModelHandle>),
    Program(Arc<ProgramHandle>),
}

pub struct ProgramHandle {
    path: Arc<std::path::Path>,
    id: String,
    pinned: AtomicBool,
    last_request_at: AtomicU64,
    bytes: u64,
    pub(crate) driver: ProgramDriver,
}
impl ProgramHandle {
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }
    pub fn audio_interfaces(
        &self,
    ) -> impl Iterator<
        Item = (
            nxrt_engine::AudioOutputFormat,
            nxrt_metadata::MediaDelivery,
            &str,
        ),
    > {
        self.driver
            .formats
            .iter()
            .map(|(format, delivery, name)| (*format, *delivery, name.as_str()))
    }
    pub fn worker_count(&self) -> usize {
        self.driver.workers.len()
    }
    pub fn parallel_policy(&self) -> &crate::driver::WorkerPolicyResolution {
        &self.driver.parallel_policy
    }
}

impl LoadedModel {
    pub(super) fn build(
        spec: &ModelSpec,
        config: &ServerConfig,
        authorities: Arc<nxrt_engine::ResourceManager>,
        control: nxrt_engine::ModelLoadControl,
    ) -> anyhow::Result<Self> {
        if spec
            .preset
            .as_ref()
            .is_none_or(|p| p.source_primary.is_none())
        {
            let selection = onnx_model_package::SelectionRequest {
                variant: spec
                    .package_variant
                    .clone()
                    .or_else(|| config.engine_config.package_variant.clone()),
                ..Default::default()
            };
            if let Some(inspection) = nxrt_model_io::program::Inspection::discover_with_selection(
                &spec.path,
                Default::default(),
                &config.engine_config.onnx_load_limits,
                &selection,
            )? {
                let selected = crate::state::selected_model_config(spec, config)?;
                let mut options = selected.engine_config.clone();
                authorities.bind(&mut options)?;
                options.package_variant = None;
                let model =
                    nxrt_engine::application::InspectedModel::from_program(inspection, options)?;
                anyhow::ensure!(
                    selected.placement_plan.is_none(),
                    "select a self-contained program without a decoder placement plan"
                );
                anyhow::ensure!(
                    selected.max_batch.is_none_or(|n| n == 1),
                    "a finite program admits one request per owner, use --max-batch 1"
                );
                anyhow::ensure!(
                    selected.output_constraint.is_none()
                        && spec.preset.as_ref().is_none_or(|p| p.defaults.is_none()
                            && p.template.is_none()
                            && p.output_constraint.resolve().is_ok_and(|c| c.is_none())),
                    "remove decoder defaults, template and output constraints from the finite program preset"
                );
                anyhow::ensure!(
                    !spec.warmup,
                    "finite programs require explicit input, disable decoder warmup"
                );
                let driver = ProgramDriver::start(model, &selected, &control)?;
                return Ok(Self::Program(Arc::new(ProgramHandle {
                    path: spec.path.clone(),
                    id: spec.id.clone(),
                    pinned: AtomicBool::new(spec.pinned),
                    last_request_at: AtomicU64::new(now_millis()),
                    bytes: spec.estimated_source_bytes(),
                    driver,
                })));
            }
        }
        Ok(Self::Engine(Arc::new(
            crate::state::build_handle_with_authorities_and_control(
                spec,
                config,
                authorities,
                control,
            )?,
        )))
    }

    pub fn id(&self) -> &str {
        match self {
            Self::Engine(h) => &h.id,
            Self::Program(h) => &h.id,
        }
    }
    pub(super) fn engine(&self) -> Option<&Arc<ModelHandle>> {
        match self {
            Self::Engine(h) => Some(h),
            Self::Program(_) => None,
        }
    }
    pub fn into_engine(self) -> Result<Arc<ModelHandle>, ModelResolutionError> {
        match self {
            Self::Engine(h) => Ok(h),
            Self::Program(h) => Err(ModelResolutionError::Unsupported(h.id.clone())),
        }
    }
    pub(super) fn workers(&self) -> &WorkerPool {
        match self {
            Self::Engine(h) => &h.engine.workers,
            Self::Program(h) => &h.driver.workers,
        }
    }
    pub(super) fn request_shutdown(&self) {
        match self {
            Self::Engine(h) => h.engine.request_shutdown(),
            Self::Program(h) => h.driver.workers.request_shutdown(),
        }
    }
    pub(crate) fn join_shutdown(&self) {
        match self {
            Self::Engine(h) => h.engine.join_shutdown(),
            Self::Program(h) => h.driver.workers.join_shutdown(),
        }
    }
    pub fn shutdown(&self) {
        self.request_shutdown();
        self.join_shutdown()
    }
    pub(super) fn statuses(&self) -> Vec<crate::driver::WorkerRuntimeStatus> {
        match self {
            Self::Engine(h) => h.engine.worker_statuses(),
            Self::Program(h) => h.driver.statuses(),
        }
    }
    pub(super) fn warmup(&self) -> anyhow::Result<Duration> {
        self.engine()
            .context("finite programs require explicit inputs for warmup")?
            .warmup()
    }
    pub(super) fn last_request_at(&self) -> &AtomicU64 {
        match self {
            Self::Engine(h) => &h.last_request_at,
            Self::Program(h) => &h.last_request_at,
        }
    }
    pub(super) fn is_pinned(&self) -> bool {
        match self {
            Self::Engine(h) => h.is_pinned(),
            Self::Program(h) => h.pinned.load(Ordering::Acquire),
        }
    }
    pub(super) fn set_pinned(&self, pinned: bool) {
        match self {
            Self::Engine(h) => h.set_pinned(pinned),
            Self::Program(h) => h.pinned.store(pinned, Ordering::Release),
        }
    }
    pub(super) fn resident_bytes(&self) -> u64 {
        match self {
            Self::Engine(h) => h.resident_bytes(),
            Self::Program(h) => h.bytes,
        }
    }
    pub(super) fn active_request_count(&self) -> usize {
        match self {
            Self::Engine(h) => h.active_request_count(),
            Self::Program(h) => h
                .driver
                .workers
                .statuses()
                .iter()
                .map(|w| w.active_turns)
                .sum(),
        }
    }
    pub(super) fn retained(&self) -> bool {
        match self {
            Self::Engine(h) => Arc::strong_count(h) > 1,
            Self::Program(h) => Arc::strong_count(h) > 1,
        }
    }
    pub(super) fn protected(&self) -> bool {
        match self {
            Self::Engine(h) => ModelHandle::is_eviction_protected(h),
            Self::Program(_) => self.is_pinned() || self.retained() || self.workers().has_turns(),
        }
    }
    pub(super) fn release(self) {
        match self {
            Self::Engine(h) => {
                if let Some(h) = Arc::into_inner(h) {
                    h.shutdown()
                }
            }
            Self::Program(h) => {
                h.driver.workers.request_shutdown();
                if let Some(h) = Arc::into_inner(h) {
                    h.driver.workers.shutdown()
                }
            }
        }
    }
}
