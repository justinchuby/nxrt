//! Ordered selection of a whole fixed-bank program. The session owns the
//! identity check. Only the provider understands the state representation.
mod checkpoint;
pub(in crate::state) use checkpoint::{FixedBase, FixedInvocation, FixedStep};
mod step;
use super::*;
use crate::state::StateSlots;
pub use checkpoint::{
    FixedBundleBinding, FixedBundleUpload, FixedHostReadback, FixedOutputReadback,
};
use nxrt_ep_api::{
    EpError, TensorMut, TensorView,
    state_region::{
        FeedbackAvailability, FeedbackCapacity, FeedbackDrain, FeedbackFieldOrder,
        FeedbackSnapshot, FeedbackStorage, FeedbackSubmission, FixedBundleCompiler,
        FixedBundleFactory, FixedBundleKernel,
    },
};
use nxrt_ir::state::{BundleSpec, FixedBundleFeedback, NativeStateGraph};
use std::time::Duration;
pub use step::{
    FixedBundleStep, LocalFixedBundleDrain, PendingFixedBundleStep, PreservedFixedBundleStep,
    ReadyFixedBundleStep,
};

const PROFILE: &str = "fixed-bundle-feedback";

struct Origin {
    provider: String,
    device: DeviceId,
    slots: Option<checkpoint::Slots>,
    inputs: checkpoint::HostPorts,
    outputs: checkpoint::HostPorts,
}

impl Origin {
    // A retained Host input can lose its completion proof between binding
    // and dispatch (including while uploading the state checkpoint).
    fn check_backing(&self, inputs: &[TensorView]) -> Result<()> {
        for (index, input) in inputs.iter().enumerate() {
            if input
                .retained_backing()
                .is_some_and(|owner| !owner.completion_is_valid())
            {
                return Err(rejected(format!(
                    "fixed {} input #{index} lost its completion proof. Retry with fresh Host storage",
                    self.provider
                )));
            }
        }
        Ok(())
    }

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
/// plan destruction. Cross program boundaries by explicit sharing or transfer.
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

/// A process-local compiled projection. Share it across requests without
/// retaining any writer, checkpoint owner, state bank or mapped request.
/// The provider, device and compilation policy are fixed.
pub struct PreparedFixedBundle {
    provider: String,
    device: DeviceId,
    state_bytes: usize,
    schema: Vec<(String, BundleSpec)>,
    inputs: checkpoint::HostPorts,
    outputs: checkpoint::HostPorts,
    factory: Arc<dyn FixedBundleFactory>,
}

impl PreparedFixedBundle {
    /// Provision a fresh execution instance. Reauthorize slots for this
    /// caller or pass no bindings for local execution. A local-only
    /// preparation cannot be upgraded to exact Host transfer.
    pub fn bind(
        &self,
        capacity: FeedbackCapacity,
        bindings: &[FixedBundleBinding<'_>],
    ) -> Result<FixedBundleProgram> {
        capacity.validate().map_err(|e| rejected(e.to_string()))?;
        if self.schema.is_empty() && !bindings.is_empty() {
            return Err(rejected("fixed program prepared for local execution. Select with named bindings to enable exact Host transfer".into()));
        }
        let slots = checkpoint::Slots::bind(
            self.schema.iter().map(|(name, spec)| (name.as_str(), spec)),
            bindings,
        )?;
        let origin = Arc::new(Origin {
            provider: self.provider.clone(),
            device: self.device,
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            slots,
        });
        let kernel = self
            .factory
            .clone()
            .bind(capacity)
            .map_err(|e| origin.error("bind", e))?;
        FixedBundleProgram::checked(origin, kernel, capacity, self.state_bytes)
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
        Self::choose(
            source,
            offers,
            capacity,
            bindings,
            |compiler, graph| compiler.compile(graph, capacity).map(Some),
            |origin, kernel, bytes| Self::checked(origin, kernel, capacity, bytes),
        )
    }

    fn choose<'a, C, P>(
        source: &NativeStateGraph,
        offers: impl Iterator<
            Item = (
                &'a dyn ExecutionProvider,
                Option<&'a dyn FixedBundleCompiler>,
            ),
        >,
        capacity: FeedbackCapacity,
        bindings: &[FixedBundleBinding<'_>],
        compile: impl Fn(
            &dyn FixedBundleCompiler,
            &FixedBundleFeedback,
        ) -> nxrt_ep_api::Result<Option<C>>,
        finish: impl FnOnce(Arc<Origin>, C, usize) -> Result<P>,
    ) -> Result<StateSelection<P>> {
        capacity.validate().map_err(|e| rejected(e.to_string()))?;
        let schema = source.graph().inputs().iter().filter_map(|&id| {
            let spec = source.plan().schema().bundle_spec(id)?;
            let input = source
                .graph()
                .value(id)
                .name
                .as_deref()
                .expect("validated graph input");
            Some((input, spec))
        });
        let slots = checkpoint::Slots::bind(schema.clone(), bindings)?;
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
            // A local program has the same logical schema, even when the
            // caller did not authorize Host transfers. Size it only on acceptance.
            let state_bytes = match &slots {
                Some(layout) => layout.bytes,
                None => checkpoint::local_bytes(schema.clone())?,
            };
            let Some(compiled) =
                compile(compiler, graph).map_err(|source| SessionError::StateProvider {
                    profile: PROFILE,
                    phase: "compile",
                    provider: ep.name().to_owned(),
                    source,
                })?
            else {
                declines.push(decline("no on-demand movable feedback factory"));
                continue;
            };
            let origin = Arc::new(Origin {
                provider: ep.name().to_owned(),
                device: ep.device_id(),
                inputs: checkpoint::HostPorts::capture(
                    source,
                    slots.is_some(),
                    "input",
                    source.graph().inputs(),
                ),
                outputs: checkpoint::HostPorts::capture(
                    source,
                    slots.is_some(),
                    "output",
                    source.graph().outputs(),
                ),
                slots,
            });
            return Ok(StateSelection {
                declines,
                program: Some(finish(origin, compiled, state_bytes)?),
            });
        }
        Ok(StateSelection {
            declines,
            program: None,
        })
    }

    fn checked(
        origin: Arc<Origin>,
        kernel: Box<dyn FixedBundleKernel>,
        capacity: FeedbackCapacity,
        expected: usize,
    ) -> Result<Self> {
        let storage = kernel.storage();
        if expected != storage.state_bytes {
            return Err(rejected(format!(
                "{} reported {} state bytes, expected {expected}. Recompile with the original fixed bundle schema",
                origin.provider, storage.state_bytes
            )));
        }
        if storage.banks != capacity.banks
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
        Ok(Self {
            origin,
            kernel,
            storage,
        })
    }

    /// Capture only reusable code and field schemas when the EP supports it.
    pub fn prepared(&self) -> Option<PreparedFixedBundle> {
        let factory = self.kernel.factory()?;
        Some(PreparedFixedBundle {
            provider: self.origin.provider.clone(),
            device: self.origin.device,
            state_bytes: self.storage.state_bytes,
            inputs: self.origin.inputs.clone(),
            outputs: self.origin.outputs.clone(),
            schema: self
                .origin
                .slots
                .as_ref()
                .map(checkpoint::Slots::schema)
                .unwrap_or_default(),
            factory,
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

    /// Ask about reusable slots before choosing a transfer or a forward.
    /// None means the EP does not report availability. This reserves nothing
    /// and cannot establish completion or authorize a writer handoff.
    pub fn availability(&mut self) -> Result<Option<FeedbackAvailability>> {
        let Some(free) = self.kernel.availability() else {
            return Ok(None);
        };
        if free.free_banks > self.storage.banks || free.free_lanes > self.storage.lanes {
            return Err(rejected(format!(
                "{} reported {free:?} beyond {:?}. Check the provider's fixed feedback lease counts",
                self.provider(),
                self.storage
            )));
        }
        Ok(Some(free))
    }

    /// One field per source bundle input in declaration order, then schema order.
    pub fn seed(&mut self, fields: &[TensorView]) -> Result<FixedBundleVersion> {
        self.origin.check_backing(fields)?;
        let state = self
            .kernel
            .seed(fields)
            .map_err(|e| self.origin.error("seed", e))?;
        Ok(self.origin.version(state))
    }

    fn owns(&self, base: &FixedBundleVersion) -> bool {
        Arc::ptr_eq(&self.origin, &base.origin)
    }

    fn check(&self, base: &FixedBundleVersion) -> Result<()> {
        if !self.owns(base) {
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
        self.origin.check_backing(inputs)?;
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
        self.origin.check_backing(inputs)?;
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
