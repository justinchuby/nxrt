//! Caller-selected device constraints for the built-in provider resolver.
use crate::{
    DevicePreference, InferenceSession, Result, SessionBuilder, SessionError,
    select_execution_provider,
};
use nxrt_ir::DeviceId;

/// Select the default provider, permit explicit CPU fallback, or require one device.
/// Host I/O staging is independent of graph execution placement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceRequest {
    #[default]
    Automatic,
    Prefer(DeviceId),
    Require(DeviceId),
    /// Explicit bundled provider with Host I/O. Never selected automatically.
    #[cfg(target_os = "android")]
    RequireDriftGles,
    /// Exclusive Metal plugin in the iOS application bundle.
    #[cfg(target_os = "ios")]
    RequireDriftMetal,
}

#[cfg(any(target_os = "android", target_os = "ios"))]
impl DeviceRequest {
    #[cfg(target_os = "android")]
    const BUNDLED_DRIFT: Self = Self::RequireDriftGles;
    #[cfg(target_os = "ios")]
    const BUNDLED_DRIFT: Self = Self::RequireDriftMetal;
}

/// Summary of the prepared session. Partition counts are unavailable for a
/// standalone executor with no source cover. No execution timing is implied.
#[derive(Debug)]
pub struct DevicePlacement {
    pub primary: DeviceId,
    pub mixed: bool,
    pub regions: Option<usize>,
    pub transfers: Option<usize>,
    /// Local diagnostics only. Provider errors may include private paths.
    pub cpu_fallback_reason: Option<String>,
}

impl SessionBuilder {
    /// Replace previous provider selection with a built-in device request.
    /// Only provider unavailability during selection may redirect to CPU.
    /// Never retry a failed load, compilation, or execution on another device.
    /// Validate graph ownership before handing the session to the caller.
    pub fn build_for_device(
        self,
        request: DeviceRequest,
    ) -> Result<(InferenceSession, DevicePlacement)> {
        let mut unavailable = None;
        let builder = match request {
            #[cfg(any(target_os = "android", target_os = "ios"))]
            DeviceRequest::BUNDLED_DRIFT => self
                .execution_provider(std::sync::Arc::new(crate::plugin_interop::bundled_drift()?)),
            DeviceRequest::Automatic => self.device(DevicePreference::Auto),
            DeviceRequest::Prefer(device) | DeviceRequest::Require(device) => {
                let preference = DevicePreference::Explicit {
                    device_type: device.device_type,
                    index: device.index,
                };
                match select_execution_provider(&preference) {
                    Ok(ep) => self.execution_provider(ep),
                    Err(SessionError::ExecutionProviderUnavailable(reason))
                        if matches!(request, DeviceRequest::Prefer(_))
                            && device != DeviceId::cpu() =>
                    {
                        unavailable = Some(reason);
                        self.device(DevicePreference::Cpu)
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        let session = builder.build()?;
        let placement = DevicePlacement::inspect(&session, request, unavailable)?;
        Ok((session, placement))
    }
}

impl DevicePlacement {
    fn inspect(
        session: &InferenceSession,
        request: DeviceRequest,
        unavailable: Option<String>,
    ) -> Result<Self> {
        let plan = session.heterogeneous_plan();
        let devices = || {
            plan.into_iter()
                .flat_map(|p| &p.partitions)
                .map(|p| p.device)
        };
        let primary = devices().next().unwrap_or_else(|| session.device_id());
        let has_host_op = primary != DeviceId::cpu() && session.host_graph_op().is_some();
        let mixed = has_host_op || devices().any(|id| id != primary);
        let mut reason = unavailable.or_else(|| {
            session
                .execution_provider_fallback_report()
                .map(|r| r.to_string())
        });
        if let DeviceRequest::Require(target) | DeviceRequest::Prefer(target) = request {
            let strict = matches!(request, DeviceRequest::Require(_));
            let allowed = |id| id == target || (!strict && id == DeviceId::cpu());
            if !allowed(primary)
                || devices().any(|id| !allowed(id))
                || (strict && (has_host_op || reason.is_some()))
            {
                return Err(SessionError::ExecutionProviderUnavailable(format!(
                    "requested {target:?} but graph placement includes a different device; choose an available device or permit CPU fallback"
                )));
            }
            if target != DeviceId::cpu() && (mixed || primary == DeviceId::cpu()) {
                reason.get_or_insert_with(|| {
                    "Some graph operations require CPU execution.".to_owned()
                });
            }
        }
        // Host ports use cpu:0 even for exclusive plugin execution. Verify
        // ownership independently of the storage device.
        #[cfg(any(target_os = "android", target_os = "ios"))]
        if request == DeviceRequest::BUNDLED_DRIFT {
            let count = plan.map_or(1, |p| p.partitions.len());
            if count == 0
                || session.host_graph_op().is_some()
                || reason.is_some()
                || !(0..count).all(|index| {
                    session
                        .execution_region(index)
                        .is_some_and(|r| r.provider == "ml_drift")
                })
            {
                return Err(SessionError::ExecutionProviderUnavailable(
                    "The bundled Drift provider did not own the entire plan. Select CPU explicitly."
                        .into(),
                ));
            }
        }
        Ok(Self {
            primary,
            mixed,
            regions: plan.map(|p| p.partitions.len()),
            transfers: plan.map(|p| p.transfers.len()),
            cpu_fallback_reason: reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::DeviceType;

    #[test]
    fn only_selection_failure_can_fall_back() {
        let device = DeviceId::new(DeviceType::Custom(4321), 0);
        let strict = SessionBuilder::new().build_for_device(DeviceRequest::Require(device));
        assert!(matches!(
            strict,
            Err(SessionError::ExecutionProviderUnavailable(_))
        ));
        let preferred = SessionBuilder::new().build_for_device(DeviceRequest::Prefer(device));
        assert!(matches!(preferred, Err(SessionError::NoModelSource)));
    }
}
