//! Ordered selection of a whole fixed-bank program. The session owns the
//! identity check. Only the provider understands the state representation.
mod checkpoint;
use super::*;
use crate::state::StateSlots;
pub use checkpoint::{FixedBundleBinding, FixedBundleUpload};
use nxrt_ep_api::{
    EpError, TensorMut, TensorView,
    state_region::{
        FeedbackCapacity, FeedbackDrain, FeedbackSnapshot, FeedbackStorage, FeedbackSubmission,
        FixedBundleCompiler, FixedBundleKernel,
    },
};
use nxrt_ir::state::NativeStateGraph;
use std::time::Duration;

const PROFILE: &str = "fixed-bundle-feedback";

struct Origin {
    provider: String,
    device: DeviceId,
    slots: Option<checkpoint::Slots>,
}

impl Origin {
    fn error(&self, phase: &'static str, source: EpError) -> SessionError {
        SessionError::StateProvider {
            profile: PROFILE,
            phase,
            provider: self.provider.clone(),
            source,
        }
    }
    fn version(self: &Arc<Self>, value: Box<dyn FeedbackSnapshot>) -> FixedBundleVersion {
        FixedBundleVersion {
            origin: self.clone(),
            value,
            standby: None,
        }
    }
}

/// One immutable snapshot. Keep it in a StateHandle or retain a pin across
/// plan destruction. Read and seed explicitly to cross program boundaries.
pub struct FixedBundleVersion {
    origin: Arc<Origin>,
    value: Box<dyn FeedbackSnapshot>,
    standby: Option<Arc<StateSlots>>,
}

impl FixedBundleVersion {
    pub fn read(&self, fields: &mut [TensorMut]) -> Result<()> {
        self.value
            .read(fields)
            .map_err(|e| self.origin.error("read", e))
    }
}

/// Caller-local program with private staging and no implicit current version.
pub struct FixedBundleProgram {
    origin: Arc<Origin>,
    kernel: Box<dyn FixedBundleKernel>,
    storage: FeedbackStorage,
}

impl FixedBundleProgram {
    /// Opt into advancing all static bundles together. Project once on the
    /// first capable EP. All declines leave the supplied native graph intact.
    /// Pass an empty binding list for local execution, or name every bundle
    /// to require exact transfer with caller-authorized Host slots.
    pub fn select(
        source: &NativeStateGraph,
        providers: &[&dyn ExecutionProvider],
        capacity: FeedbackCapacity,
        bindings: &[FixedBundleBinding<'_>],
    ) -> Result<StateSelection<Self>> {
        Self::select_from(
            source,
            providers.iter().map(|&ep| (ep, ep.fixed_bundle_compiler())),
            capacity,
            bindings,
        )
    }

    fn select_from<'a>(
        source: &NativeStateGraph,
        offers: impl Iterator<
            Item = (
                &'a dyn ExecutionProvider,
                Option<&'a dyn FixedBundleCompiler>,
            ),
        >,
        capacity: FeedbackCapacity,
        bindings: &[FixedBundleBinding<'_>],
    ) -> Result<StateSelection<Self>> {
        capacity.validate().map_err(|e| rejected(e.to_string()))?;
        let slots = checkpoint::Slots::bind(source, bindings)?;
        let mut declines = Vec::new();
        let mut projected = None;
        for (ep, compiler) in offers {
            let decline = |reason| StateDecline {
                profile: PROFILE,
                provider: ep.name().to_owned(),
                device: ep.device_id(),
                reason,
            };
            let Some(compiler) = compiler else {
                declines.push(decline("no fixed bundle compiler"));
                continue;
            };
            if slots.is_some() && !compiler.supports_exact_transfer() {
                declines.push(decline(
                    "provider cannot guarantee lossless fixed bundle transfer",
                ));
                continue;
            }
            let graph = match &projected {
                Some(graph) => graph,
                None => projected.insert(source.clone().lower_fixed_feedback().map_err(rejected)?),
            };
            if let StateSupport::Decline(reason) = compiler.probe(graph, capacity) {
                declines.push(decline(reason));
                continue;
            }
            let origin = Arc::new(Origin {
                provider: ep.name().to_owned(),
                device: ep.device_id(),
                slots,
            });
            let kernel = compiler
                .compile(graph, capacity)
                .map_err(|e| origin.error("compile", e))?;
            let storage = kernel.storage();
            if origin
                .slots
                .as_ref()
                .is_some_and(|s| s.bytes != storage.state_bytes)
                || storage.banks != capacity.banks
                || storage.lanes != capacity.lanes
                || storage
                    .bank_bytes
                    .checked_add(storage.staging_bytes)
                    .is_none_or(|n| n > capacity.max_buffer_bytes)
            {
                return Err(rejected(format!(
                    "{} returned {storage:?} for {capacity:?}. Check the provider's fixed feedback allocation and buffer limit",
                    origin.provider
                )));
            }
            return Ok(StateSelection {
                declines,
                program: Some(Self {
                    origin,
                    kernel,
                    storage,
                }),
            });
        }
        Ok(StateSelection {
            declines,
            program: None,
        })
    }

    pub fn provider(&self) -> &str {
        &self.origin.provider
    }
    pub fn device(&self) -> DeviceId {
        self.origin.device
    }
    pub fn storage(&self) -> FeedbackStorage {
        self.storage
    }

    /// One field per source bundle input in declaration order, then schema order.
    pub fn seed(&mut self, fields: &[TensorView]) -> Result<FixedBundleVersion> {
        let state = self
            .kernel
            .seed(fields)
            .map_err(|e| self.origin.error("seed", e))?;
        Ok(self.origin.version(state))
    }

    fn check(&self, base: &FixedBundleVersion) -> Result<()> {
        if !Arc::ptr_eq(&self.origin, &base.origin) {
            return Err(rejected(format!(
                "foreign fixed bundle for {}. Read the source and seed this program explicitly",
                self.provider()
            )));
        }
        Ok(())
    }

    /// Synchronous private transition. Keep ordinary outputs private until
    /// the write ticket accepts the returned version.
    pub fn stage(
        &mut self,
        base: &FixedBundleVersion,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<FixedBundleVersion> {
        self.check(base)?;
        let state = self
            .kernel
            .stage(&*base.value, inputs, outputs)
            .map_err(|e| self.origin.error("stage", e))?;
        Ok(self.origin.version(state))
    }

    /// The EP stages borrowed inputs before returning. No caller storage or
    /// write ticket is lent to the device.
    pub fn submit(
        &mut self,
        base: &FixedBundleVersion,
        inputs: &[TensorView],
    ) -> Result<PendingFixedBundle> {
        self.check(base)?;
        let pending = self
            .kernel
            .submit(&*base.value, inputs)
            .map_err(|e| self.origin.error("submit", e))?;
        Ok(PendingFixedBundle {
            origin: self.origin.clone(),
            pending,
        })
    }
}

/// May outlive the program. Drop can wait for the device. Release outside
/// coordinator locks and use discard to observe completion errors.
#[must_use = "finish or discard the pending fixed bundle transition"]
pub struct PendingFixedBundle {
    origin: Arc<Origin>,
    pending: Box<dyn FeedbackSubmission>,
}

impl PendingFixedBundle {
    /// Give up the result without waiting. Pass the drain to a caller-owned
    /// worker, or keep polling it. A thread-affine EP returns the original
    /// submission. Cancel the write ticket separately before handing off.
    pub fn try_into_drain(self) -> std::result::Result<FixedBundleDrain, Self> {
        match self.pending.try_into_drain() {
            Ok(pending) => Ok(FixedBundleDrain {
                origin: self.origin,
                pending,
            }),
            Err(pending) => Err(Self {
                origin: self.origin,
                pending,
            }),
        }
    }

    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        self.pending.wait_timeout(timeout)
    }
    pub fn finish(self, outputs: &mut [TensorMut]) -> Result<FixedBundleVersion> {
        let state = self
            .pending
            .finish(outputs)
            .map_err(|e| self.origin.error("finish", e))?;
        Ok(self.origin.version(state))
    }
    pub fn discard(self) -> Result<()> {
        self.pending
            .discard()
            .map_err(|e| self.origin.error("discard", e))
    }
}

/// Movable completion only. No output access, successor or write authority.
/// Drop may block. Keep it off coordinator locks and observe errors with wait.
#[must_use = "wait for device retirement outside coordinator locks"]
pub struct FixedBundleDrain {
    origin: Arc<Origin>,
    pending: Box<dyn FeedbackDrain + Send>,
}

impl FixedBundleDrain {
    /// A timeout leaves all resources with this drain.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        self.pending.wait_timeout(timeout)
    }

    pub fn wait(self) -> Result<()> {
        self.pending
            .discard()
            .map_err(|e| self.origin.error("discard", e))
    }
}

#[cfg(test)]
mod tests;
