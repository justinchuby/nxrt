//! Ordered, whole-region selection. The provider receives an immutable proof,
//! never a mutable graph or a store during probing and compilation.
mod fixed;
use super::{Result, SessionError, rejected};
pub(super) use fixed::{FixedBase, FixedInvocation, FixedStep};
pub use fixed::{
    FixedBundleBinding, FixedBundleDrain, FixedBundleProgram, FixedBundleStep, FixedBundleUpload,
    FixedBundleVersion, FixedHostReadback, FixedOutputReadback, LocalFixedBundleDrain,
    PendingFixedBundle, PendingFixedBundleStep, PreparedFixedBundle, PreservedFixedBundleStep,
    ReadyFixedBundleStep,
};
use nxrt_ep_api::{
    ExecutionProvider,
    state_region::{StateCompiler, StateKernel, StateRegion, StateSupport},
};
use nxrt_ir::DeviceId;
use std::sync::Arc;

#[derive(Debug)]
pub struct StateDecline {
    pub profile: &'static str,
    pub provider: String,
    pub device: DeviceId,
    pub reason: &'static str,
}

/// Only a successful selection with no program permits tensor fallback.
/// A compile error must be surfaced even when a later EP could run the graph.
pub struct StateSelection<P> {
    pub declines: Vec<StateDecline>,
    pub program: Option<P>,
}

pub struct StateProgram<R: StateRegion> {
    // Stable identity even for zero-sized third-party profiles.
    region: Arc<R>,
    provider: String,
    device: DeviceId,
    kernel: Box<dyn StateKernel<R>>,
}

pub(super) struct Offer<'a, R: StateRegion> {
    compiler: &'a dyn StateCompiler<R>,
    provider: String,
    device: DeviceId,
}

impl<'a, R: StateRegion> Offer<'a, R> {
    /// No compilation before one provider accepts every stage.
    pub(super) fn probe(
        regions: &[R],
        providers: &[&'a dyn ExecutionProvider],
    ) -> StateSelection<Self> {
        let mut declines = Vec::new();
        for &ep in providers {
            match Self::probe_one(regions, ep, R::compiler(ep)) {
                Ok(offer) => {
                    return StateSelection {
                        declines,
                        program: Some(offer),
                    };
                }
                Err(miss) => declines.push(miss),
            }
        }
        StateSelection {
            declines,
            program: None,
        }
    }

    pub(super) fn probe_one(
        regions: &[R],
        ep: &dyn ExecutionProvider,
        compiler: Option<&'a dyn StateCompiler<R>>,
    ) -> std::result::Result<Self, StateDecline> {
        let decline = |reason| StateDecline {
            profile: R::PROFILE,
            provider: ep.name().to_owned(),
            device: ep.device_id(),
            reason,
        };
        let compiler = compiler.ok_or_else(|| decline("no compiler for this state profile"))?;
        for region in regions {
            if let StateSupport::Decline(reason) = compiler.probe(region) {
                return Err(decline(reason));
            }
        }
        Ok(Self {
            compiler,
            provider: ep.name().to_owned(),
            device: ep.device_id(),
        })
    }

    pub(super) fn compile_all(&self, regions: Vec<R>) -> Result<Vec<StateProgram<R>>> {
        regions.into_iter().map(|r| self.compile(r)).collect()
    }

    pub(super) fn compile(&self, region: R) -> Result<StateProgram<R>> {
        let region = Arc::new(region);
        let kernel =
            self.compiler
                .compile(&region)
                .map_err(|source| SessionError::StateProvider {
                    profile: R::PROFILE,
                    phase: "compile",
                    provider: self.provider.clone(),
                    source,
                })?;
        Ok(StateProgram {
            region,
            kernel,
            provider: self.provider.clone(),
            device: self.device,
        })
    }
}

impl<R: StateRegion> StateProgram<R> {
    /// Probe in the caller's placement order. Every offer covers all nodes,
    /// guards, ordered exports and recovery semantics of the typed profile.
    pub fn select(region: R, providers: &[&dyn ExecutionProvider]) -> Result<StateSelection<Self>> {
        let StateSelection { declines, program } =
            Offer::probe(std::slice::from_ref(&region), providers);
        Ok(StateSelection {
            declines,
            program: program.map(|offer| offer.compile(region)).transpose()?,
        })
    }

    pub fn region(&self) -> &R {
        &self.region
    }
    pub fn provider(&self) -> &str {
        &self.provider
    }
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// The store owns the private candidate until this synchronous dispatch
    /// succeeds and the caller chooses to publish it. Errors are terminal for
    /// this attempt, including incomplete provider output.
    pub fn dispatch(&self, mut invocation: R::Invocation<'_>) -> Result<R::Completion> {
        if !std::ptr::eq(self.region.as_ref(), R::source(&invocation)) {
            return Err(rejected(format!(
                "{} on {} received a foreign binding, bind against the selected region",
                R::PROFILE,
                self.provider
            )));
        }
        let failure = |phase, source| SessionError::StateProvider {
            profile: R::PROFILE,
            phase,
            provider: self.provider.clone(),
            source,
        };
        let completion = self
            .kernel
            .run(&mut invocation)
            .map_err(|e| failure("dispatch", e))?;
        R::validate_completion(&invocation, &completion)
            .map_err(|e| failure("completion validation", e))?;
        Ok(completion)
    }
}

#[cfg(test)]
mod conv;

#[cfg(test)]
mod selection;
