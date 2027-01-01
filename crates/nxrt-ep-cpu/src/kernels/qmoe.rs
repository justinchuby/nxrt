//! CPU block-quantized projections over selected expert banks.
//!
//! Integer expert weights use ORT's expert-major layout
//! `[experts, out_features, in_features / pack_size]`, where
//! `pack_size = 8 / expert_weight_bits`. Values are packed least-significant
//! bits first along the input-feature (K) axis. Scales use
//! `[experts, out_features, in_features / block_size]`; optional zero points
//! pack block values least-significant bits first in
//! `[experts, out_features, ceil(blocks / pack_size)]`.
//!
//! By default this preserves the resident baseline. With
//! `NXRT_WEIGHT_OFFLOAD=1`, external mmap-backed expert tensors are
//! validated as expert-major, routes are computed first, and only the batch's
//! unique selected expert slices are dequantized one at a time and released
//! after all routed tokens consume them. Non-pageable layouts fall back to the
//! resident path without changing results.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, Weak};

use nxrt_ep_api::{
    EpError, ExternalMmapRegion, Kernel, KernelFactory, Result, TensorBacking, TensorMetadata,
    TensorMut, TensorView, WorkspaceLayout, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};

use nxrt_ir::weight_layout::{
    ExpertQuantization, ExpertStorageOrder, ExpertTensorLayout, WeightRegionCatalog,
};

use super::decoded_projection::{DecodedProjectionPlan, ProjectionScratch};
use super::matmul_nbits::dequantize_nbits_row;
use super::moe::{DenseExpertWeights, ExpertProjection, MoeAttributes, MoeWorkspace};
use super::routing_workspace::RoutingArena;
use super::{check_arity, write_dense_f32};
use nxrt_ep_api::routed_experts::{ExpertGroup, ExpertGroupCounts, ExpertRoutes};
mod expert_body;
mod input_workspace;
use crate::DerivedWeightMemory;
use crate::resources::{DerivedWeightGrant, WeightAdmission};
use crate::weight_offload::{
    WeightOffloadMode, checked_host_budget, effective_host_budget_u64, metrics,
    weight_offload_prefetch_default,
};
use expert_body::ExpertBody;
use input_workspace::Inputs as InputSnapshots;

/// Factory for the ORT contrib `QMoE` operator.
pub struct QMoEFactory {
    host_cache: WeightOffloadHostCache,
}

impl QMoEFactory {
    pub(crate) fn new(host_cache: WeightOffloadHostCache) -> Self {
        Self { host_cache }
    }
}

/// An actual expert key, never a position in an ordering buffer.
struct PrefetchExpertId(usize);

#[derive(Debug, thiserror::Error)]
#[error(
    "could not start a host worker: {source}; reduce concurrent CPU work or set {}=0 before creating the session",
    crate::weight_offload::WEIGHT_OFFLOAD_PREFETCH_ENV
)]
struct PrefetchWorkerStartError {
    #[source]
    source: std::io::Error,
}

/// Route-grouped, per-active-expert dequantizing integer QMoE kernel.
pub struct QMoEKernel {
    layer_id: u32,
    attributes: MoeAttributes,
    bits: usize,
    block_size: usize,
    weight_offload: WeightOffloadMode,
    host_cache: WeightOffloadHostCache,
    prefetch_experts: bool,
    prepared_projection: std::cell::Cell<Option<DecodedProjectionPlan>>,
}

/// Why this kernel cannot run a given `QMoE` node, if it cannot.
///
/// This has to be answered at *claim* time, not in `create`. `GetCapability`
/// consults only the dtype and shape filters; a rejection raised later, in the
/// kernel factory, arrives after ORT has already compiled the node onto this EP
/// and is a **hard session failure that no fallback recovers from** — strictly
/// worse for the user than never claiming the node.
///
/// The sharpest case is column-wise quantization. ORT's schema leaves
/// `block_size` with no default, so an absent attribute means one scale per
/// output row (`[experts, out_features]`), while this kernel implements only
/// the blocked form (`[experts, out_features, in_features / block_size]`, block
/// a power of two ≥ 16). ORT's own CPU kernel *does* run the column-wise form,
/// so claiming and then failing would take a working model and kill it. The
/// same is true of `use_sparse_mixer=1` and of non-integer `quant_type`.
/// Declining here is a capability answer, not a performance one; the fix is to
/// implement the missing paths.
///
/// Implemented by running the factory's own attribute parse, so a limit cannot
/// be added to `create` without appearing here too.
fn unsupported_reason(node: &Node) -> Option<String> {
    quantized_moe_attributes(node).err().map(|e| e.to_string())
}

/// Everything `QMoEFactory::create` validates, in one place so that
/// [`unsupported_reason`] and the factory cannot disagree.
fn quantized_moe_attributes(node: &Node) -> Result<(MoeAttributes, usize, usize)> {
    let attributes = MoeAttributes::from_node(node)?;
    let bits = int_attr(node, "expert_weight_bits", 4)?;
    if !matches!(bits, 1 | 2 | 4 | 8) {
        return Err(error(format!(
            "expert_weight_bits must be one of {{1, 2, 4, 8}}, got {bits}"
        )));
    }
    let block_size = int_attr(node, "block_size", 0)?;
    if block_size < 16 || !(block_size as usize).is_power_of_two() {
        return Err(error(format!(
            "block_size must be a power of two and at least 16, got {block_size}"
        )));
    }
    let quant_type = match node.attr("quant_type") {
        Some(attr) => attr
            .as_str()
            .ok_or_else(|| error("attribute quant_type must be a string"))?,
        None => "int",
    };
    if quant_type != "int" {
        return Err(error(format!(
            "quant_type='{quant_type}' is unsupported; this kernel implements integer affine QMoE only"
        )));
    }
    Ok((attributes, bits as usize, block_size as usize))
}

impl KernelFactory for QMoEFactory {
    fn expert_bank_metadata(
        &self,
        graph: &nxrt_ir::Graph,
        node: &Node,
    ) -> Result<Vec<nxrt_ep_api::ExpertBankMetadata>> {
        Ok(nxrt_ep_api::expert_banks::qmoe_metadata(graph, node))
    }

    fn weight_delivery(&self, node: &Node) -> nxrt_ep_api::NodeWeightDelivery {
        nxrt_ep_api::NodeWeightDelivery::Atomic(nxrt_ep_api::AtomicWeightBank::new(
            (2..node.inputs().len().min(14)).collect(),
            nxrt_ep_api::LazyWeightDelivery::BorrowHostMapping {
                boundary: nxrt_ep_api::LazyWeightBoundary::QMoe,
            },
        ))
    }

    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _input_dtypes: &[nxrt_ir::DataType],
    ) -> Option<String> {
        unsupported_reason(node)
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(QMoEKernel::new(node, self.host_cache.clone())?))
    }
}

/// A dispatch's banks and serial decode lane stay exclusively on the main
/// thread. The fixed plan bounds logical scratch owners, not Rayon workers.
struct QMoEWorkspace<'a> {
    experts: MoeWorkspace<'a>,
    decoder: ProjectionScratch<'a>,
    plan: DecodedProjectionPlan,
}

/// Geometry resolved from the input and FC2's packed K axis, never guessed
/// from the FC1 gate width. Preparation and execution use the same bound.
struct Dimensions {
    experts: usize,
    rows: usize,
    hidden: usize,
    inter: usize,
    fc1_size: usize,
}

mod execution;

mod streaming;
use streaming::*;

mod expert_cache;
pub(crate) use expert_cache::*;

/// Run one ordered group stream with at most one load ahead. Only the loader
/// moves to the worker; task metadata and compute remain on the calling thread.
/// All channels leave scope before scoped joining, including callback errors.
fn run_prefetched_expert_groups<W: Send, T>(
    tasks: impl IntoIterator<Item = (usize, T)>,
    mut load: impl FnMut(usize) -> Result<W> + Send,
    mut compute: impl FnMut(usize, T, &W) -> Result<()>,
) -> Result<()> {
    use std::sync::mpsc;
    std::thread::scope(|scope| -> Result<()> {
        let (req_tx, req_rx) = mpsc::channel::<PrefetchExpertId>();
        let (res_tx, res_rx) = mpsc::channel::<Result<W>>();
        std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                while let Ok(PrefetchExpertId(expert)) = req_rx.recv() {
                    let leased = load(expert);
                    if res_tx.send(leased).is_err() {
                        break;
                    }
                }
            })
            .map_err(|source| EpError::Backend {
                operation: "QMoE route-first expert prefetch",
                source: Box::new(PrefetchWorkerStartError { source }),
            })?;
        let mut groups = tasks.into_iter().peekable();
        if let Some((expert, _)) = groups.peek() {
            req_tx.send(PrefetchExpertId(*expert)).map_err(|_| {
                error(format!("route-first prefetch request channel closed before expert {expert}; inspect the worker failure and retry the operation"))
            })?;
        }
        while let Some((expert, expert_tasks)) = groups.next() {
            let weights = res_rx.recv().map_err(|_| {
                error(format!("route-first prefetch response channel closed while awaiting expert {expert}; inspect the worker failure and retry the operation"))
            })??;
            if let Some((next, _)) = groups.peek() {
                req_tx.send(PrefetchExpertId(*next)).map_err(|_| {
                    error(format!("route-first prefetch request channel closed before expert {next}; inspect the worker failure and retry the operation"))
                })?;
            }
            compute(expert, expert_tasks, &weights)?;
        }
        Ok(())
    })
}

fn lease_route_first_expert(
    host_cache: &HostCacheOperation<'_>,
    expert: usize,
    fc1: &QuantizedExperts<'_>,
    fc2: &QuantizedExperts<'_>,
    fc3: Option<&QuantizedExperts<'_>>,
    memory: &ExpertMemoryScope<'_>,
) -> Result<ExpertExecution> {
    lease_route_first_expert_with(host_cache, expert, fc1, fc2, fc3, memory, || {
        memory.load(expert, fc1, fc2, fc3)
    })
}

fn lease_route_first_expert_with(
    host_cache: &HostCacheOperation<'_>,
    expert: usize,
    fc1: &QuantizedExperts<'_>,
    fc2: &QuantizedExperts<'_>,
    fc3: Option<&QuantizedExperts<'_>>,
    memory: &ExpertMemoryScope<'_>,
    transient: impl FnOnce() -> Result<ExpertExecution>,
) -> Result<ExpertExecution> {
    let lease = host_cache.lease(expert, memory, |grant| {
        DequantizedExpert::load(expert, fc1, fc2, fc3, true, grant)
    })?;
    let (execution, read_from_mmap) = match lease {
        ExpertLease::Hit(weights) => (ExpertExecution::Dense(weights), false),
        ExpertLease::Filled(weights) => (ExpertExecution::Dense(weights), true),
        ExpertLease::Transient => (transient()?, true),
        ExpertLease::Refused(reason) => (ExpertExecution::RowStreamed { expert, reason }, true),
    };
    if read_from_mmap {
        let mut bytes_read = fc1
            .expert_source_bytes(expert)?
            .checked_add(fc2.expert_source_bytes(expert)?)
            .ok_or_else(|| error("selected expert byte count overflow"))?;
        if let Some(source) = fc3 {
            bytes_read = bytes_read
                .checked_add(source.expert_source_bytes(expert)?)
                .ok_or_else(|| error("selected expert byte count overflow"))?;
        }
        metrics().record_bytes_read(bytes_read).map_err(error)?;
    }
    Ok(execution)
}

mod quantized;
use quantized::*;

fn checked_product(factors: &[usize], context: &str) -> Result<usize> {
    nxrt_ir::weight_layout::checked_product(factors, context)
        .map_err(|failure| error(failure.to_string()))
}

fn checked_byte_count(elements: usize, element_size: usize, context: &str) -> Result<usize> {
    nxrt_ir::weight_layout::checked_byte_count(elements, element_size, context)
        .map_err(|failure| error(failure.to_string()))
}

fn checked_tensor_layout(name: &str, shape: &[usize], dtype: DataType) -> Result<usize> {
    let elements = checked_product(shape, &format!("{name} element count"))?;
    checked_byte_count(elements, dtype.byte_size(), &format!("{name} byte count"))?;
    Ok(elements)
}

fn checked_range(index: usize, width: usize, context: &str) -> Result<std::ops::Range<usize>> {
    nxrt_ir::weight_layout::checked_range(index, width, context)
        .map_err(|failure| error(failure.to_string()))
}

fn preflight_row_ranges(rows: usize, width: usize, context: &str) -> Result<()> {
    if rows != 0 {
        checked_range(rows - 1, width, context)?;
    }
    Ok(())
}

fn optional_input<'a, 'b>(
    inputs: &'a [TensorView<'b>],
    index: usize,
) -> Option<&'a TensorView<'b>> {
    inputs.get(index).filter(|input| !input.is_absent())
}

fn validate_bias(
    name: &str,
    inputs: &[TensorView],
    index: usize,
    experts: usize,
    width: usize,
) -> Result<()> {
    if let Some(bias) = optional_input(inputs, index) {
        require_exact_shape(name, bias.shape, &[experts, width])?;
    }
    Ok(())
}

fn require_dtype(name: &str, input: &TensorView, dtype: DataType) -> Result<()> {
    if input.dtype != dtype {
        return Err(error(format!(
            "{name} requires {dtype:?}, got {:?}",
            input.dtype
        )));
    }
    Ok(())
}

fn require_rank(name: &str, shape: &[usize], rank: usize) -> Result<()> {
    if shape.len() != rank {
        return Err(error(format!(
            "{name} must be {rank}-D, got shape {shape:?}"
        )));
    }
    Ok(())
}

fn require_exact_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have shape {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn int_attr(node: &Node, name: &str, default: i64) -> Result<i64> {
    match node.attr(name) {
        Some(attr) => attr
            .as_int()
            .ok_or_else(|| error(format!("attribute {name} must be an integer"))),
        None => Ok(default),
    }
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("QMoE: {}", message.into()))
}

// Test-only observation of actual metadata planning, scoped to the calling
// thread so unrelated parallel tests cannot turn a warm-cache check into noise.
#[cfg(test)]
thread_local! {
    static WORKSPACE_METADATA_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests;
