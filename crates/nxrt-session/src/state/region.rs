//! Ordered, whole-region selection. The provider receives an immutable proof,
//! never a mutable graph or a store during probing and compilation.
use super::{Result, SessionError, rejected};
use nxrt_ep_api::{
    ExecutionProvider,
    state_region::{StateCompiler, StateKernel, StateRegion, StateSupport},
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

struct Offer<'a, R: StateRegion> {
    compiler: &'a dyn StateCompiler<R>,
    provider: String,
    device: DeviceId,
}

impl<'a, R: StateRegion> Offer<'a, R> {
    /// No compilation before one provider accepts every stage.
    fn probe(regions: &[R], providers: &[&'a dyn ExecutionProvider]) -> StateSelection<Self> {
        let mut declines = Vec::new();
        for &ep in providers {
            let provider = ep.name().to_owned();
            let device = ep.device_id();
            let reason = match R::compiler(ep) {
                None => "no compiler for this state profile",
                Some(compiler) => {
                    let decline = regions
                        .iter()
                        .find_map(|region| match compiler.probe(region) {
                            StateSupport::Whole => None,
                            StateSupport::Decline(reason) => Some(reason),
                        });
                    let Some(reason) = decline else {
                        return StateSelection {
                            declines,
                            program: Some(Self {
                                compiler,
                                provider,
                                device,
                            }),
                        };
                    };
                    reason
                }
            };
            declines.push(StateDecline {
                provider,
                device,
                reason,
            });
        }
        StateSelection {
            declines,
            program: None,
        }
    }

    fn compile(&self, region: R) -> Result<StateProgram<R>> {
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

    pub(super) fn select_all(
        regions: Vec<R>,
        providers: &[&dyn ExecutionProvider],
    ) -> Result<StateSelection<Vec<Self>>> {
        let StateSelection { declines, program } = Offer::probe(&regions, providers);
        let program = program
            .map(|offer| {
                regions
                    .into_iter()
                    .map(|r| offer.compile(r))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        Ok(StateSelection { declines, program })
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
