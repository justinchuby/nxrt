//! Compiled QNN binaries are immutable inputs to session preparation.
//! Each private kernel pins the exact context that supplied its graph.

use std::fmt::Write;
use std::sync::Arc;

use nxrt_ep_api::{
    EpContext, ExecutionProvider, SharedEpContextArtifact, SharedWeightSessionGuard,
};
use nxrt_ir::{Graph, Node};
use sha2::{Digest, Sha256};

use super::{QnnContextBinding, QnnExecutionProvider};
use crate::error::{QnnError, Result};
use crate::kernel::QnnCompiledGraphKernel;
use crate::runtime::{ContextGraphMetadata, QnnRuntime};
use crate::shared_context::QnnSharedContext;

// These are the backend and API identities exposed by the live library.
// QNN still validates the opaque binary against the physical device.
fn context_target(runtime: &QnnRuntime) -> (String, String) {
    let api = runtime.api_version();
    let version = format!(
        "core:{}.{}.{}/backend:{}.{}.{}",
        api.coreApiVersion.major,
        api.coreApiVersion.minor,
        api.coreApiVersion.patch,
        api.backendApiVersion.major,
        api.backendApiVersion.minor,
        api.backendApiVersion.patch,
    );
    let fingerprint = format!(
        "{}:{}:{}",
        runtime.backend(),
        runtime.library().backend_id(),
        runtime.build_id().unwrap_or("unknown"),
    );
    (version, fingerprint)
}

pub(super) fn validate_context_target(runtime: &QnnRuntime, ctx: &EpContext<'_>) -> Result<()> {
    let (version, fingerprint) = context_target(runtime);
    // Third-party contexts can carry a QAIRT release string instead of
    // our core/backend API pair. Leave those untagged binaries to QNN.
    if ctx.device_fingerprint.is_empty() && !ctx.ep_version.starts_with("core:") {
        return Ok(());
    }
    for (field, declared, live) in [
        (
            "hardware_architecture",
            &ctx.device_fingerprint,
            &fingerprint,
        ),
        ("ep_sdk_version", &ctx.ep_version, &version),
    ] {
        if !declared.is_empty() && declared != live {
            return Err(QnnError::InvalidConfig {
                field,
                reason: format!(
                    "compiled context declares {declared:?}, live runtime reports {live:?}; recompile the original model for this target"
                ),
            });
        }
    }
    Ok(())
}

/// Separate from the mutable context used to compile fresh partitions.
struct ReplayBinary {
    key: String,
    encoded_bytes: usize,
    context: Arc<QnnSharedContext>,
    kernels: crate::kernel::ReplayKernels,
}

impl SharedEpContextArtifact for ReplayBinary {
    fn context_id(&self) -> &str {
        &self.key
    }

    fn byte_size(&self) -> usize {
        // Logical artifact size. QNN does not report physical residency here.
        self.encoded_bytes
    }

    fn profile_count(&self) -> usize {
        self.context.graph_names().len()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl QnnExecutionProvider {
    pub(super) fn serialize_context(
        &self,
        shared: &QnnSharedContext,
    ) -> nxrt_ep_api::Result<EpContext<'static>> {
        let data = shared.serialize_binary()?;
        let (version, fingerprint) = context_target(shared.runtime());
        Ok(EpContext::new(
            self.name(),
            version,
            data,
            Vec::new(),
            fingerprint,
        ))
    }

    // Each restored binary has its own graph namespace and lifetime. Neither a
    // failed build nor another session can switch a live kernel to a new binary.
    pub(super) fn bind_binary(
        &self,
        graph: &Graph,
        ctx: &EpContext<'_>,
        session: Option<&SharedWeightSessionGuard>,
    ) -> Result<Vec<Node>> {
        let existing = {
            let binding = self
                .identity
                .context
                .lock()
                .expect("QNN context mutex poisoned");
            if let Some(session) = session
                && !matches!(&*binding, QnnContextBinding::Grouped { guard, .. } if guard.group().ptr_eq(session.group()))
            {
                return Err(QnnError::SharedContext {
                    resource: session.group().group_id().into(),
                    reason: "session and provider have different owners; attach the provider to this exact weight group before binding".into(),
                });
            }
            binding.active().map(|shared| Arc::clone(shared.runtime()))
        };
        let runtime = match existing {
            Some(runtime) => runtime,
            None => QnnRuntime::new(self.identity.config.clone())?,
        };
        validate_context_target(&runtime, ctx)?;
        let metadata = runtime.inspect_context_binary(&ctx.data)?;
        if metadata.backend_id != runtime.library().backend_id() {
            return Err(QnnError::InvalidConfig {
                field: "EPContext.backend_id",
                reason: format!(
                    "binary backend {} differs from live backend {}; recompile for {}",
                    metadata.backend_id,
                    runtime.library().backend_id(),
                    runtime.backend()
                ),
            });
        }
        let mut plans = Vec::new();
        for &id in &ctx.covered_nodes {
            let node = graph.try_node(id).ok_or_else(|| QnnError::InvalidConfig {
                field: "EPContext.covered_nodes",
                reason: format!("missing {id:?}; bind the context to its original graph"),
            })?;
            let name = node
                .attributes
                .get("partition_name")
                .map(|value| {
                    value.as_str().ok_or_else(|| QnnError::InvalidConfig {
                        field: "EPContext.partition_name",
                        reason: format!(
                            "node {id:?} requires a UTF-8 graph name; re-export the context"
                        ),
                    })
                })
                .transpose()?
                .filter(|s| !s.is_empty());
            let mut matching = metadata
                .graphs
                .iter()
                .filter(|g| name.is_none_or(|n| n == g.name));
            let (Some(info), None) = (matching.next(), matching.next()) else {
                return Err(QnnError::InvalidConfig {
                    field: "EPContext.partition_name",
                    reason: format!(
                        "node {id:?} requested {name:?}; specify exactly one compiled graph from {:?}",
                        metadata.graph_names
                    ),
                });
            };
            validate_boundary(&runtime, graph, node, info)?;
            plans.push((node, info));
        }
        // Validate every caller's declaration even on a cache hit. Only
        // explicitly targeted, immutable binaries can enter a sharing group.
        let session = session.filter(|_| {
            metadata.supports_shared_replay
                && !ctx.device_fingerprint.is_empty()
                && !ctx.ep_version.is_empty()
        });
        let binary = self.open_binary(runtime, &ctx.data, session)?;
        plans
            .into_iter()
            .map(|(node, info)| {
                let kernel = binary.kernels.bind(&binary.context, info)?;
                Ok(self.identity.executable_node(
                    node.inputs().to_vec(),
                    node.output_values().collect(),
                    kernel,
                ))
            })
            .collect()
    }
    fn open_binary(
        &self,
        runtime: Arc<QnnRuntime>,
        data: &[u8],
        session: Option<&SharedWeightSessionGuard>,
    ) -> Result<Arc<ReplayBinary>> {
        let open = |key| -> Result<_> {
            Ok(Arc::new(ReplayBinary {
                key,
                encoded_bytes: data.len(),
                context: QnnSharedContext::from_binary(runtime.clone(), data)?,
                kernels: Default::default(),
            }))
        };
        let Some(session) = session else {
            return open(String::new());
        };
        let mut key = String::from("qnn-binary:");
        for byte in Sha256::digest(data) {
            let _ = write!(&mut key, "{byte:02x}");
        }
        let (shared, _) = session.get_or_create_ep_context(
            &self.shared_weight_namespace(),
            &key,
            session.label(),
            std::iter::empty(),
            || -> Result<Arc<dyn SharedEpContextArtifact>> { Ok(open(key.clone())?) },
        )?;
        let artifact: Arc<dyn std::any::Any + Send + Sync> = shared;
        artifact
            .downcast::<ReplayBinary>()
            .ok()
            .filter(|cached| cached.key == key && Arc::ptr_eq(cached.context.runtime(), &runtime))
            .ok_or_else(|| QnnError::SharedContext {
                resource: key,
                reason: "binary belongs to a different QNN runtime; use a separate weight group"
                    .into(),
            })
    }
}

fn validate_boundary(
    runtime: &QnnRuntime,
    graph: &Graph,
    node: &Node,
    info: &ContextGraphMetadata,
) -> Result<()> {
    let checks = QnnCompiledGraphKernel::validation_outputs(&info.name, &info.outputs)?;
    for (kind, ports, specs) in [
        ("input", node.inputs(), info.inputs.as_slice()),
        (
            "output",
            node.outputs(),
            &info.outputs[..info.outputs.len() - checks.len()],
        ),
    ] {
        let invalid = |reason: String| QnnError::InvalidConfig {
            field: "EPContext.boundary",
            reason: format!(
                "graph '{}' {kind} {reason}; re-export with the original ordered tensor boundary",
                info.name
            ),
        };
        if ports.len() != specs.len() {
            return Err(invalid(format!(
                "count {} does not match binary count {}",
                ports.len(),
                specs.len()
            )));
        }
        for (slot, (port, spec)) in ports.iter().zip(specs).enumerate() {
            let value = port.ok_or_else(|| invalid(format!("{slot} is omitted")))?;
            let dtype = graph
                .value(value)
                .tensor_dtype()
                .ok_or_else(|| invalid(format!("{slot} requires a tensor")))?;
            let dims = crate::lowering::require_static_dims(runtime.backend(), graph, value)?;
            let native = match spec.quant {
                crate::shared_context::QuantEncoding::None => {
                    crate::lowering::onnx_to_qnn_dtype(dtype)
                }
                _ => crate::lowering::onnx_to_qnn_fixed_point_dtype(dtype),
            };
            if native != Some(spec.data_type) || dims != spec.dims {
                return Err(invalid(format!(
                    "{slot} declared {dtype:?} {dims:?}, binary '{}' requires QNN type {:#x} {:?}",
                    spec.qnn_name, spec.data_type, spec.dims
                )));
            }
        }
    }
    Ok(())
}
