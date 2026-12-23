//! Ordered, whole-region selection. The provider receives an immutable proof,
//! never a mutable graph or a store during probing and compilation.
use super::{Result, SessionError, rejected};
use nxrt_ep_api::{
    ExecutionProvider,
    state_region::{StateKernel, StateRegion, StateSupport},
};
use nxrt_ir::DeviceId;
use std::sync::Arc;

#[derive(Debug)]
pub struct StateDecline {
    pub provider: String,
    pub device: DeviceId,
    pub reason: &'static str,
}

/// Only a successful selection with no program permits tensor fallback.
/// A compile error must be surfaced even when a later EP could run the graph.
pub struct StateSelection<R: StateRegion> {
    pub declines: Vec<StateDecline>,
    pub program: Option<StateProgram<R>>,
}

pub struct StateProgram<R: StateRegion> {
    // Stable identity even for zero-sized third-party profiles.
    region: Arc<R>,
    provider: String,
    device: DeviceId,
    kernel: Box<dyn StateKernel<R>>,
}

impl<R: StateRegion> StateProgram<R> {
    /// Probe in the caller's placement order. Every offer covers all nodes,
    /// guards, ordered exports and recovery semantics of the typed profile.
    pub fn select(region: R, providers: &[&dyn ExecutionProvider]) -> Result<StateSelection<R>> {
        let mut declines = Vec::new();
        for &ep in providers {
            let provider = ep.name().to_owned();
            let device = ep.device_id();
            let reason = match R::compiler(ep) {
                None => "no compiler for this state profile",
                Some(compiler) => match compiler.probe(&region) {
                    StateSupport::Decline(reason) => reason,
                    StateSupport::Whole => {
                        let region = Arc::new(region);
                        let kernel = compiler.compile(&region).map_err(|source| {
                            SessionError::StateProvider {
                                profile: R::PROFILE,
                                phase: "compile",
                                provider: provider.clone(),
                                source,
                            }
                        })?;
                        return Ok(StateSelection {
                            declines,
                            program: Some(Self {
                                region,
                                provider,
                                device,
                                kernel,
                            }),
                        });
                    }
                },
            };
            declines.push(StateDecline {
                provider,
                device,
                reason,
            });
        }
        Ok(StateSelection {
            declines,
            program: None,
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
