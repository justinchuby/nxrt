#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
//! Opt-in host-owned mixed execution on Apple silicon.
pub mod fleet;
pub mod provider;
use nxrt_engine::native_decode::{HostPlacement, HostPlacementRun};

use anyhow::{Result, ensure};
use nxrt_ep_ane::prefill::{Admission, Counters};
use nxrt_ep_api::ExecutionProvider;
use nxrt_scheduler::residency::{ResidencyBudget, ResidencyOffer, plan_residency};
use std::sync::OnceLock;
use std::{
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
    sync::Arc,
};

/// Split prefill funds regions during EP specialization. Explicit fleet
/// assignments and host policies use their own residency constraints.
#[derive(Clone, Debug)]
pub struct ApplePlacement {
    pub decode: bool,
    /// Preserve Q4_0 codes as blockwise constants during MIL lowering.
    pub blockwise: bool,
    linear_prefill: bool,
    direct_input: bool,
    decode_pair_us: Option<std::num::NonZeroU16>,
    /// Maximum extra parallel programs per independent component pool.
    pub prefill_pipelines: Option<NonZeroUsize>,
    pipeline_mix: Arc<[(NonZeroUsize, std::num::NonZeroU32)]>,
    tile_rows: NonZeroUsize,
    exact_prefill: Option<nxrt_ep_ane::prefill::ExactPrefill>,
    pub weight_bytes: NonZeroU64,
    pub prompt_rows: NonZeroUsize,
    pub decode_steps: usize,
    /// Compare streamed host and device projections on real single-row calls.
    pub calibrate_projection: bool,
    pub drift_projection: Option<PathBuf>,
    drift_prefill: Option<PathBuf>,
    prefix_owner: Option<Arc<fleet::Regions>>,
    assigned: Option<Arc<fleet::Regions>>,
    replicas: NonZeroUsize,
    siblings: Option<Arc<Model>>,
}

struct Model {
    pools: Box<[Arc<nxrt_ep_ane::prefill::ProgramPool>]>,
    next: std::sync::atomic::AtomicUsize,
    // Destroy programs before releasing their model-level grants.
    runtime: Option<Arc<nxrt_ep_ane::prefill::RuntimeBudget>>,
    funding: OnceLock<(Vec<(u32, usize)>, nxrt_engine::ProcessorExternalAdmission)>,
}

impl Model {
    fn new(policy: &ApplePlacement) -> Self {
        let pools = (0..policy.replicas.get())
            .map(|_| {
                if let Some(extra) = policy.prefill_pipelines {
                    return Arc::new(nxrt_ep_ane::prefill::ProgramPool::with_prefill_pipelines(
                        extra,
                    ));
                }
                policy.decode_pair_us.map_or_else(Arc::default, |us| {
                    Arc::new(nxrt_ep_ane::prefill::ProgramPool::with_decode_pairing(us))
                })
            })
            .collect();
        Self {
            runtime: (policy.drift_prefill.is_some() && policy.assigned.is_none())
                .then(Arc::default),
            pools,
            next: Default::default(),
            funding: OnceLock::new(),
        }
    }

    // Assign once per attached executor. There is no lock or device choice
    // in the token loop, and later siblings reuse already funded programs.
    fn attach_pool(&self) -> &Arc<nxrt_ep_ane::prefill::ProgramPool> {
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        &self.pools[i % self.pools.len()]
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppleModel")
            .field("funded", &self.funding.get().is_some())
            .finish()
    }
}

impl ApplePlacement {
    fn fund(
        &self,
        budget: &nxrt_ep_ane::prefill::RuntimeBudget,
        scope: &nxrt_engine::ProcessorAllocationScope,
    ) {
        let scope = scope.clone();
        let mut grants = Vec::new();
        budget.initialize(self.weight_bytes, move |bytes| {
            let grant = scope
                .reserve_external(bytes, nxrt_engine::ProcessorAllocationRole::DerivedWeights)
                .map_err(|e| format!(
                    "could not reserve {bytes} ANE weight bytes. Reduce --ane-weight-bytes or raise the memory limit. {e:#}"
                ))?;
            grants.push(grant);
            tracing::info!(bytes, "reserved additional ANE prefill weights");
            Ok(())
        });
    }

    /// Shared model budget, with concrete projection choices made by the EP.
    pub fn split_prefill(library: PathBuf) -> Self {
        Self {
            linear_prefill: true,
            drift_prefill: Some(library),
            decode_steps: 0,
            ..Self::new(false)
        }
    }

    fn profile(&self) -> nxrt_ep_ane::prefill::Profile {
        nxrt_ep_ane::prefill::Profile {
            tile_rows: self.tile_rows,
            exact_prefill: self.exact_prefill,
            linear_prefill: self.linear_prefill,
            ..provider::profile(self.decode)
        }
    }

    pub fn new(decode: bool) -> Self {
        Self {
            decode,
            weight_bytes: NonZeroU64::new(2 << 30).unwrap(),
            prompt_rows: NonZeroUsize::new(128).unwrap(),
            decode_steps: 32,
            calibrate_projection: false,
            blockwise: false,
            linear_prefill: false,
            direct_input: true,
            decode_pair_us: None,
            prefill_pipelines: None,
            pipeline_mix: Arc::default(),
            tile_rows: provider::profile(decode).tile_rows,
            exact_prefill: None,
            drift_projection: None,
            drift_prefill: None,
            prefix_owner: None,
            assigned: None,
            replicas: NonZeroUsize::MIN,
            siblings: None,
        }
    }
}

struct PlacementRun {
    worker_policy: ApplePlacement,
    admission: Arc<Admission>,
    counters: Arc<Counters>,
}

impl HostPlacement for ApplePlacement {
    fn for_component(
        &self,
        _name: &str,
        scope: &nxrt_engine::ProcessorAllocationScope,
    ) -> Result<Option<Arc<dyn HostPlacement>>> {
        ensure!(
            self.assigned.is_none() && self.prefix_owner.is_none() && self.siblings.is_none(),
            "fixed region assignments and shared decoder pools are scoped to one graph. Select independent Host placement for a multi-graph workflow"
        );
        let mut policy = self.clone();
        policy.linear_prefill = true;
        let mut model = Model::new(&policy);
        policy.fund(model.runtime.get_or_insert_with(Arc::default), scope);
        policy.siblings = Some(Arc::new(model));
        Ok(Some(Arc::new(policy)))
    }
    fn attach(
        &self,
        cpu: Arc<dyn ExecutionProvider>,
    ) -> Result<(Arc<dyn ExecutionProvider>, Box<dyn HostPlacementRun>)> {
        let mut worker_policy = self.clone();
        let model = worker_policy
            .siblings
            .get_or_insert_with(|| Arc::new(Model::new(self)));
        let admission = Arc::new(
            model
                .runtime
                .clone()
                .map(Admission::runtime)
                .unwrap_or_default(),
        );
        let pool = model.attach_pool();
        let ep = if let Some(library) = &self.drift_prefill {
            provider::packed_prefill(cpu, self.profile(), library)?
        } else {
            provider::provider(cpu, self.profile(), self.drift_projection.as_deref())?
        }
        .with_direct_normalization(self.direct_input)
        .with_admission(admission.clone())
        .with_program_pool(match (&self.prefix_owner, &self.assigned) {
            (Some(owner), Some(local)) => Arc::new(pool.prefix_view(&owner.0, &local.0)?),
            _ => pool.clone(),
        });
        let ep = if self.blockwise {
            ep.with_blockwise_weights()
        } else {
            ep
        };
        let ep = if self.calibrate_projection {
            ep.with_projection_calibration()?
        } else {
            ep
        };
        let counters = ep.counters();
        if tracing::enabled!(tracing::Level::DEBUG) {
            counters.enable_timing();
        }
        Ok((
            Arc::new(ep),
            Box::new(PlacementRun {
                worker_policy,
                admission,
                counters,
            }),
        ))
    }
}
impl HostPlacementRun for PlacementRun {
    fn active_decoders(&self) -> Option<&std::sync::atomic::AtomicUsize> {
        self.worker_policy.siblings.as_ref()?.pools[0].active_decoders()
    }
    fn paired_dispatches(&self) -> usize {
        self.counters.paired_dispatches()
    }

    fn has_prefill_work(&self, graph: &nxrt_ir::Graph, rows: NonZeroUsize) -> Result<bool> {
        let policy = &self.worker_policy;
        if policy
            .siblings
            .as_ref()
            .is_some_and(|m| m.runtime.is_some())
        {
            // No fixed mask exists. Let the EP price the packed peer as well.
            return Ok(rows.get() > 1);
        }
        let Some((slots, _)) = policy.siblings.as_ref().and_then(|m| m.funding.get()) else {
            return Ok(false);
        };
        let offers = policy.profile().estimate_regions(graph, rows)?;
        Ok(offers.iter().any(|r| {
            r.prefill_saved_us > 0.
                && policy.assigned.as_ref().map_or_else(
                    || slots.contains(&(r.node.0, r.weight_bytes.get())),
                    |local| local.0.contains(&(r.node.0, r.weight_bytes)),
                )
        }))
    }

    fn worker_policy(&self) -> Arc<dyn HostPlacement> {
        Arc::new(self.worker_policy.clone())
    }
    fn commit(
        &self,
        graph: &nxrt_ir::Graph,
        scope: &nxrt_engine::ProcessorAllocationScope,
    ) -> Result<()> {
        let policy = &self.worker_policy;
        if let Some(budget) = policy.siblings.as_ref().and_then(|m| m.runtime.as_ref()) {
            policy.fund(budget, scope);
            return Ok(());
        }
        let regions = policy.profile().estimate_regions_with_pipeline_mix(
            graph,
            policy.prompt_rows,
            &policy.pipeline_mix,
        )?;
        let (selected, bytes) = if let Some(assigned) = &policy.assigned {
            let indices = assigned.resolve(&regions)?;
            if indices.is_empty() {
                // The global optimizer can leave all regions on the fallback.
                self.admission.commit(std::iter::empty())?;
                return Ok(());
            }
            let bytes = indices
                .iter()
                .try_fold(0u64, |sum, &i| {
                    sum.checked_add(regions[i].weight_bytes.get() as u64)
                })
                .and_then(|sum| sum.checked_mul(policy.replicas.get() as u64))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "ANE replica weight size overflow. Reduce the assigned regions or replicas"
                    )
                })?;
            (indices, bytes)
        } else {
            let offers = regions
                .iter()
                .map(|r| ResidencyOffer {
                    bytes: NonZeroU64::new(r.weight_bytes.get() as u64)
                        .expect("nonzero Apple weight size"),
                    prefill_savings_ns: (r.prefill_saved_us * 1000.) as u64,
                    decode_savings_ns: (r.decode_saved_us * policy.decode_steps as f64 * 1000.)
                        as u64,
                    // Rank steady-state service after warmup.
                    setup_ns: 0,
                })
                .collect::<Vec<_>>();
            let plan = plan_residency(
                &offers,
                ResidencyBudget {
                    bytes: policy.weight_bytes.get(),
                    max_regions: None,
                },
            );
            ensure!(
                !plan.selected.is_empty(),
                "no profitable immutable ANE regions fit {} bytes for the expected workload. Increase the ANE weight budget, adjust the prompt estimate or disable ANE",
                policy.weight_bytes
            );
            (plan.selected, plan.bytes)
        };
        let model = self
            .worker_policy
            .siblings
            .as_ref()
            .expect("attached placement");
        let slots = selected
            .iter()
            .map(|&i| (regions[i].node.0, regions[i].weight_bytes.get()))
            .collect::<Vec<_>>();
        if let Some(owner) = &policy.prefix_owner {
            ensure!(
                model.funding.get().is_some_and(|(prior, _)| prior
                    .iter()
                    .copied()
                    .eq(owner.0.iter().map(|&(id, b)| (id, b.get())))),
                "shorter ANE prefix has no matching funded owner. Load the primary cut first"
            );
        } else if let Some((prior, _)) = model.funding.get() {
            ensure!(
                prior == &slots,
                "ANE worker placement differs from the primary owner. Reload the original model with the same placement"
            );
        } else {
            let grant = scope
                .reserve_external(bytes, nxrt_engine::ProcessorAllocationRole::DerivedWeights)?;
            model.funding.set((slots, grant)).map_err(|_| {
                anyhow::anyhow!(
                    "concurrent ANE primary admission. Start the primary before its workers"
                )
            })?;
        }
        self.admission
            .commit(selected.iter().map(|&i| &regions[i]))?;
        tracing::info!(
            regions = selected.len(),
            weight_bytes = bytes,
            decode = policy.decode,
            drift = policy.drift_projection.is_some(),
            "admitted ANE placement"
        );
        Ok(())
    }
}

impl Drop for PlacementRun {
    fn drop(&mut self) {
        if let Some(timing) = self.counters.pipeline_timing()
            && timing.pairs > 0
        {
            tracing::debug!(?timing, "ANE paired host calls");
        }
        let (compiled, calls, rows) = self.counters.snapshot();
        let (surface_bytes, reused_surface_bytes) = self.counters.surface_bytes();
        for decision in self.counters.projection_decisions() {
            tracing::info!(
                node = decision.node.0,
                host_ns = decision.host_ns,
                drift_ns = decision.device_ns,
                drift_selected = decision.device_selected,
                "packed projection calibration"
            );
        }
        tracing::info!(
            compiled,
            calls,
            rows,
            surface_bytes,
            reused_surface_bytes,
            padding_rows = self.counters.padding_rows(),
            paired_dispatches = self.counters.paired_dispatches(),
            parallel_projection_pairs = self.counters.parallel_projection_pairs(),
            pipeline_pairs = self.counters.pipeline_pairs(),
            contraction_pairs = self.counters.contraction_pairs(),
            staged_bytes = self.counters.staged_bytes(),
            host_projection_calls = self.counters.host_projections(),
            drift_calls = self.counters.packed_calls(),
            "Apple decoder execution"
        );
    }
}

#[test]
fn sibling_executors_cycle_only_through_funded_program_sets() {
    let mut policy = ApplePlacement::new(false);
    let shared = Model::new(&policy);
    assert!(Arc::ptr_eq(shared.attach_pool(), shared.attach_pool()));
    policy.replicas = NonZeroUsize::new(2).unwrap();
    let independent = Model::new(&policy);
    let first = independent.attach_pool();
    assert!(!Arc::ptr_eq(first, independent.attach_pool()));
    assert!(Arc::ptr_eq(first, independent.attach_pool()));
}
