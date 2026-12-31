//! Heterogeneous placement and execution.
//!
//! The planner selects complete provider offers in source coordinates.
//! Assembly fixes boundary ports and release points before the first run.
//! Direct and routed calls use the same schedule. A session retains each
//! allocation until all readers and any outstanding transfers finish.
//!
//! Mixed regions require fixed tensor boundaries. Dynamic values may
//! stay private to a compiled Host region. A transfer is shared by readers
//! of the same value on the same destination provider.
//!
//! See docs/execution/HETEROGENEOUS_PLACEMENT.md for the execution contract.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

use nxrt_cost_model::{Cost, PlacementCostModel};
use nxrt_ep_api::abi::{
    CLOSED_SOURCE_REGION_REQUIRED, FixedRecording, NativeLeafNodePolicy, NativeLeafRegionOffers,
    OrtGraphView, PluginDeviceAllocation, PluginDevicePorts, PluginOutputDisposition,
    StrictDeviceProbe, uses_runtime_leaf_compatibility,
};
use nxrt_ep_api::executor_artifacts::ExecutorKernelScope;
use nxrt_ep_api::source_region::SourceBoundary;
use nxrt_ep_api::{
    DeviceBuffer, DeviceId, DeviceType, EpError, EpId, ExecutionProvider, KernelStructure,
    SourceRegionClaim,
};
pub use nxrt_executor::ProviderPlacement;
use nxrt_executor::selected::shares_host_boundary;
#[cfg(test)]
use nxrt_executor::{contains_model_function_calls, expand_model_function_nodes};
use nxrt_executor::{
    placement_source,
    selected::{
        OutputPositions, RegionBuffer, RegionExecution, RegionFeed, RegionInputs, RegionOutputs,
        SuppliedHostInputs, TensorInputPlan,
    },
};
use nxrt_ir::{
    DataType, Graph, GraphViewCache, Node, NodeId, TensorLayout, ValueId, WeightRef,
    as_static_shape,
};
use nxrt_loader::{OnnxLoadLimits, WeightStore};

use crate::error::{Result, SessionError};
use crate::executor::{Executor, executor_owns_node};
use crate::placement::{EpCandidate, LoweredCoverCost, PlacementControl, PlacementPlanner};
use crate::plugin_provider::{
    DeviceBatch, DeviceRegionPorts, StrictDeviceAdmission, StrictDeviceRegionOffer,
};
use crate::session_plan::{NativeRegions, RecordingOwner, SessionPlan};
use crate::tensor::{DeviceIoBinding, Tensor};

// Choose offers and validate source ownership and boundary shapes.
mod assignment;
mod decisions;
mod device_cover;
mod geometry;
mod host_completion;
mod host_discovery;
mod host_offers;
mod host_search;
mod priority;

// Compile the selected partitions and fix the program and its ports.
mod assembly;
mod device_compile;
mod extraction;
mod lifetimes;
mod partitions;
mod ports;
mod program;

// Manage backing allocations, transfers and binding lifetimes.
mod fixed_append;
mod host_bindings;
mod residents;
pub use residents::RegionBoundaryMemoryStats;
mod shared;
mod storage;
mod transfers;

// Run the same schedule for direct and routed calls.
mod device_dispatch;
mod execution;
mod lane;
mod native_dispatch;
mod schedule;
mod sibling;

use assembly::RegionBindings;
pub(crate) use assembly::RegionPlanBuilder;
pub(crate) use assignment::{HostBoundaryProofs, plan_assigned};
use assignment::{
    HostShapeCuts, finalize_host_cover, host_exclusive_conflict, host_exclusive_conflict_reason,
    output_symbols, plan_host_cover, plan_placement_regions, plan_selected_regions,
    select_placement_regions, validate_device_host_cut_shapes, validate_host_cover_shapes,
    validate_partition_ports, validate_region_shape_relations,
};
use decisions::validate_extracted_graph_claims;
pub use decisions::{
    PlacementDecision, classify_placement, guard_heterogeneous_fallback, placement_summary,
};
pub(crate) use decisions::{place_regions, standalone_shape_refusal};
#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
use device_cover::checked_device_proposal_members;
use device_cover::{AutomaticDeviceCoverDecline, DeviceSelection, OrderedCuts};
pub(crate) use device_cover::{
    DeviceBuild, DeviceCoverPolicy, DeviceCoverVisit, DeviceHostTrialOrder, DeviceSearch,
    OrderedDeviceOffers, PinnedDeviceHostAssignment, RegionSource,
};
use device_dispatch::DeviceSubmission;
use execution::{ProducerlessSource, Publication};
use extraction::{
    extract_compiled_host_region, extract_subgraph, preserves_host_ports, subgraph_value_name,
};
pub use fixed_append::FixedAppendLane;
pub(crate) use geometry::{
    DeviceSourceGeometry, has_private_dynamic_host_edge, propagate_fixed_cut_pins,
    validate_device_source, validate_execution_subset, validate_top_level_tensor_graph,
};
use geometry::{
    TensorProgram, source_ports_requiring_fixed_geometry, static_region_value_shape,
    validate_device_geometry, validate_host_region_ports, validate_immutable_initializer_inputs,
    validate_mixed_tensor_graph, validate_static_values, validate_tensor_program_boundary,
};
use host_bindings::{BoundaryPorts, HostBindings};
pub(crate) use host_completion::validate_host_split_boundary;
use host_completion::{
    HostCompletion, HostRegionScope, require_host_region_compiler, select_closed_host_offers,
    selected_host_partitions, source_view_cache, validate_host_completion, validate_region_source,
    validate_source_for_host_regions, visit_pinned_host_cuts,
};
pub(crate) use host_discovery::{
    AutomaticHostCover, HostTerminal, OrderedHostSource, bind_discovered_host_cover,
    plan_automatic_host_cover,
};
use host_discovery::{
    HostBatch, HostCandidatePreparation, preserves_standalone_order, spans_providers,
    validate_host_offer_path,
};
pub use host_discovery::{plan, plan_with_host_region_discovery, plan_with_selected_host_regions};
pub(crate) use host_offers::{HostCoverSearchPolicy, HostOfferConstraints};
use host_offers::{
    HostCoverSearchProgress, HostWorkCache, RankedHostCover, host_invocation_key,
    host_search_offer_key,
};
pub use host_offers::{HostRegionOffer, HostRegionOffers, SelectedHostCover};
use host_search::visit_disjoint_covers;
pub use lane::{ExecutionRegion, SessionExecutionLane};
use lifetimes::{
    plan_device_submissions, plan_fixed_spans, plan_outputs, plan_releases,
    public_output_host_mirrors,
};
use partitions::{
    DeviceKernelSlot, DeviceRegionInputs, PartitionExecution, compiled_host_partition,
    compiled_partition, host_provider, order_partitions, partition_from_offer, plan_transfers,
    provider_partitions,
};
pub use partitions::{HeterogeneousPlan, Partition, Transfer};
pub(crate) use partitions::{HostCompilerFork, MixedHostWorkCache};
#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
use ports::FixedSpan;
use ports::{
    CompletedBatch, DeviceBindings, DeviceCall, DevicePorts, DeviceWorkspace, FixedPorts,
    FixedSequence, FixedSequencePolicy, FixedSequences, InputSource, NativeRegionId, OutputSlot,
    ProducerPort, ReadbackUse, RegionInput, RegionRelease, RegionStep, RegionTarget,
    can_share_fence, device_stream_refusal, host_output_copy, plan_inline_destinations,
};
pub(crate) use ports::{DeviceLane, host_regions_publish_all_outputs};
use priority::{
    ClosedHostOffers, HostOfferDiscovery, HostOfferMode, PriorityRegionSelection,
    select_priority_regions, standalone_regions,
};
pub(crate) use priority::{
    RegionSourceKind, check_whole_completion, has_fixed_source_ports,
    host_source_fits_function_expansion_budget, is_flat_host_region_source,
    is_portable_host_region_tree, is_unprepared_region_source, standalone_policy,
    validate_portable_host_calls,
};
pub(crate) use program::RegionRouting;
use program::{MappedRegion, NativeRegionBuild, ProgramPlan, RegionProgram};
use residents::{BoundaryLayout, BoundaryLayouts, RegionSlot, RegionSlots, RegionValues};
use schedule::{DeviceRun, RoutedPorts};
use shared::{BoundaryLeases, SharedBacking, SharedBoundaryPlan};
use storage::{RegionValue, ResidentStorage, ResidentValue};
use transfers::{Materialization, RegionTransfers, TransferBatch, TransferRecovery, TransferRoute};

#[cfg(test)]
std::thread_local! {
    static ORDERED_REGION_DISCOVERY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static OPTIONAL_DEVICE_FIRST_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HOST_FIRST_SPLIT_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static ORDERED_DEVICE_COVER_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ORDERED_REGION_DISCOVERY_AT_DEVICE_ATTEMPT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SOURCE_LEAF_DISCOVERY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PORTABLE_HOST_SOURCE_AUDITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn note_ordered_region_search() {
    ORDERED_REGION_DISCOVERY_CALLS.set(ORDERED_REGION_DISCOVERY_CALLS.get() + 1);
}

#[cfg(test)]
pub(crate) fn note_ordered_device_cover_attempt() {
    ORDERED_DEVICE_COVER_ATTEMPTS.set(ORDERED_DEVICE_COVER_ATTEMPTS.get() + 1);
    ORDERED_REGION_DISCOVERY_AT_DEVICE_ATTEMPT.set(ORDERED_REGION_DISCOVERY_CALLS.get());
}

#[cfg(test)]
mod tests;
