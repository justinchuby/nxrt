//! Metadata preparation is a report, never permission to launch or capture.
use crate::{RuntimeError, RuntimeResult};
use nxrt_ep_api::{WorkspaceLifetime, WorkspaceRequirement};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceBounds {
    persistent: WorkspaceRequirement,
    step: WorkspaceRequirement,
}

impl WorkspaceBounds {
    pub const NONE: Self = Self {
        persistent: WorkspaceRequirement {
            lifetime: WorkspaceLifetime::SessionPersistent,
            ..WorkspaceRequirement::NONE
        },
        step: WorkspaceRequirement::NONE,
    };

    pub(crate) fn from_requirements(
        requirements: impl IntoIterator<Item = WorkspaceRequirement>,
    ) -> Self {
        let mut bounds = Self::NONE;
        for requirement in requirements {
            let peak = match requirement.lifetime {
                WorkspaceLifetime::SessionPersistent => &mut bounds.persistent,
                WorkspaceLifetime::StepScoped => &mut bounds.step,
            };
            peak.capacity = peak.capacity.serial_peak(requirement.capacity);
            peak.alignment = peak.alignment.max(requirement.alignment);
        }
        bounds
    }

    pub(crate) fn serial_peak(self, other: Self) -> Self {
        Self::from_requirements([self.persistent, self.step, other.persistent, other.step])
    }

    /// Independent lanes hold memory concurrently. Report their total, while
    /// retaining the strongest alignment requested by any one lane.
    pub(crate) fn checked_sum(self, other: Self) -> RuntimeResult<Self> {
        fn add(
            a: WorkspaceRequirement,
            b: WorkspaceRequirement,
        ) -> RuntimeResult<WorkspaceRequirement> {
            let sum = |x: u64, y: u64| {
                x.checked_add(y).ok_or_else(|| {
                    RuntimeError::Internal(format!(
                        "combined {:?} workspace bounds exceed u64. Reduce region sizes",
                        a.lifetime
                    ))
                })
            };
            let capacity = nxrt_ep_api::CapacityRange::new(
                sum(a.capacity.minimum(), b.capacity.minimum())?,
                sum(a.capacity.preferred(), b.capacity.preferred())?,
            )
            .expect("sum preserves ordered bounds");
            Ok(WorkspaceRequirement {
                capacity,
                alignment: a.alignment.max(b.alignment),
                ..a
            })
        }
        Ok(Self {
            persistent: add(self.persistent, other.persistent)?,
            step: add(self.step, other.step)?,
        })
    }

    pub fn persistent(self) -> WorkspaceRequirement {
        self.persistent
    }
    pub fn step(self) -> WorkspaceRequirement {
        self.step
    }
}

/// Known bounds were reserved successfully. Deferred means more demand must be
/// resolved and admitted at actual eager dispatch; it never means zero demand.
/// Neither variant is a capture-readiness proof.
#[must_use = "inspect Complete versus Deferred, or explicitly require a complete metadata bound"]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkspacePreparationReport {
    Complete(WorkspaceBounds),
    Deferred {
        known: WorkspaceBounds,
        pending: Vec<String>,
    },
}

impl WorkspacePreparationReport {
    pub const NONE: Self = Self::Complete(WorkspaceBounds::NONE);

    pub fn known(&self) -> WorkspaceBounds {
        match self {
            Self::Complete(bounds) | Self::Deferred { known: bounds, .. } => *bounds,
        }
    }

    pub fn require_complete(self) -> RuntimeResult<WorkspaceBounds> {
        match self {
            Self::Complete(bounds) => Ok(bounds),
            Self::Deferred { pending, .. } => Err(RuntimeError::Internal(format!(
                "metadata workspace preparation is deferred: {}; provide concrete bindings/values or configure provable shape bounds, or use eager execution-time refinement and admission before launching these nodes",
                pending.join("; ")
            ))),
        }
    }

    /// Combine preparation passes (for example prefill and decode) without
    /// treating one completed pass as proof that another deferred pass finished.
    pub fn merge(self, other: Self) -> Self {
        let known = self.known().serial_peak(other.known());
        let deferred =
            matches!(self, Self::Deferred { .. }) || matches!(other, Self::Deferred { .. });
        let mut pending = Vec::new();
        for report in [self, other] {
            if let Self::Deferred { pending: nodes, .. } = report {
                pending.extend(nodes);
            }
        }
        if deferred {
            Self::Deferred { known, pending }
        } else {
            Self::Complete(known)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn combined_passes_keep_both_lifetime_bounds_and_never_hide_deferral() {
        let persistent = WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(128),
            alignment: 64,
            lifetime: WorkspaceLifetime::SessionPersistent,
        };
        let step = WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(256),
            alignment: 16,
            ..WorkspaceRequirement::NONE
        };
        let deferred = WorkspacePreparationReport::Deferred {
            known: WorkspaceBounds::from_requirements([persistent]),
            pending: vec!["node #7 needs live output bindings".into()],
        };
        let complete =
            WorkspacePreparationReport::Complete(WorkspaceBounds::from_requirements([step]));
        for (first, second) in [(deferred.clone(), complete.clone()), (complete, deferred)] {
            let report = first.merge(second);
            assert_eq!(report.known().persistent(), persistent);
            assert_eq!(report.known().step(), step);
            assert!(
                report
                    .require_complete()
                    .unwrap_err()
                    .to_string()
                    .contains("node #7")
            );
        }
        let unlabelled = WorkspacePreparationReport::Deferred {
            known: WorkspaceBounds::NONE,
            pending: Vec::new(),
        };
        assert!(matches!(
            unlabelled.merge(WorkspacePreparationReport::NONE),
            WorkspacePreparationReport::Deferred { .. }
        ));
        assert_eq!(
            WorkspacePreparationReport::NONE.require_complete().unwrap(),
            WorkspaceBounds::NONE
        );
    }
    #[test]
    fn independent_peaks_add_both_capacity_bounds_and_report_overflow() {
        let bounds = |minimum, preferred, alignment| {
            WorkspaceBounds::from_requirements([WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::new(minimum, preferred).unwrap(),
                alignment,
                ..WorkspaceRequirement::NONE
            }])
        };
        let a = bounds(32, 48, 64);
        let b = bounds(16, 96, 16);
        assert_eq!(a.checked_sum(b).unwrap(), bounds(48, 144, 64));
        assert_eq!(a.serial_peak(b), bounds(32, 96, 64));
        assert!(a.checked_sum(bounds(0, u64::MAX, 8)).is_err());
        assert!(a.checked_sum(bounds(u64::MAX, u64::MAX, 8)).is_err());
    }

    #[test]
    fn serial_peaks_preserve_minimum_and_preferred_independently() {
        let range = |minimum, preferred| WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::new(minimum, preferred).unwrap(),
            alignment: 16,
            ..WorkspaceRequirement::NONE
        };
        let bounds = WorkspaceBounds::from_requirements([range(64, 256), range(96, 128)]);
        assert_eq!(bounds.step().capacity.minimum(), 96);
        assert_eq!(bounds.step().capacity.preferred(), 256);
    }
}
