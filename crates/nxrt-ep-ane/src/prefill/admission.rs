//! Resident weights are either explicitly assigned or funded by the EP
//! at concrete shape specialization. Cached kernels retain their grants.
use super::tiles::best_width;
use super::*;
use nxrt_ir::NodeId;
use std::{num::NonZeroUsize, sync::OnceLock};

#[derive(Clone, Debug)]
pub struct RegionEstimate {
    pub node: NodeId,
    pub weight_bytes: NonZeroUsize,
    pub prefill_saved_us: f64,
    pub decode_saved_us: f64,
    /// Incremental benefit of one extra resident program over the planned
    /// prompt mix. Excludes the baseline projection savings.
    pub pipeline_saved_us: f64,
}

impl Profile {
    /// Validate the search limit before loading any weights.
    pub fn validate_prefill_tile_limit(max_rows: NonZeroUsize) -> Result<()> {
        if max_rows.get() > i32::MAX as usize || !max_rows.get().is_multiple_of(TILE_GROUP) {
            return Err(error(format!(
                "invalid tile cap {max_rows}. Use a signed 32-bit multiple of {TILE_GROUP}"
            )));
        }
        Ok(())
    }
}

impl Profile {
    /// Widths at which at least one prefill can improve its launch count
    /// or padding. A shared residency planner can score each width across
    /// all owners before deciding which alternatives warrant device trials.
    pub fn workload_tile_candidates(
        self,
        lengths: &[NonZeroUsize],
        max_rows: NonZeroUsize,
    ) -> Result<Vec<NonZeroUsize>> {
        self.validate()?;
        Self::validate_prefill_tile_limit(max_rows)?;
        let Some(&anchor) = lengths.iter().max() else {
            return Ok(vec![]);
        };
        if self.min_rows.get() == 1
            || lengths
                .iter()
                .any(|n| n.get() < 2 || n.get() > i32::MAX as usize)
        {
            return Err(error(
                "tile search requires a prefill-only profile and multi-token prompts within the signed 32-bit row limit",
            ));
        }
        let mut caps = std::collections::BTreeSet::new();
        let limit = max_rows
            .get()
            .min(anchor.get().next_multiple_of(TILE_GROUP));
        for rows in lengths {
            tiles::workload_caps(rows.get(), limit, &mut caps);
        }
        Ok(caps
            .into_iter()
            .filter_map(NonZeroUsize::new)
            .filter(|&width| width != self.tile_rows)
            .collect())
    }

    /// Propose one additional prefill bank for a distribution of prompt lengths.
    /// Keep the baseline estimated savings for each prompt before maximizing
    /// total savings. Repeated lengths carry their observed frequency.
    /// Only projections funded at the longest prompt can contribute.
    /// Recompile and measure the proposed width before deploying it, since
    /// changing the cap can change the optimized graph.
    pub fn workload_prefill_tile(
        self,
        graph: &Graph,
        lengths: &[NonZeroUsize],
        max_rows: NonZeroUsize,
    ) -> Result<Option<NonZeroUsize>> {
        let caps = self.workload_tile_candidates(lengths, max_rows)?;
        let Some(&anchor) = lengths.iter().max() else {
            return Ok(None);
        };
        let mut regions: Vec<_> = graph
            .nodes()
            .iter()
            .filter_map(|(_, n)| {
                if !self.candidate(graph, n) {
                    return None;
                }
                Some((n, Region::from_graph(graph, n, anchor.get())?))
            })
            .collect();
        if regions.is_empty() {
            return Ok(None);
        }
        let mut score = |tile_rows, saved: &mut [f64]| {
            let profile = Self { tile_rows, ..self };
            saved.fill(0.);
            for (node, region) in &mut regions {
                region.rows = anchor.get();
                if !profile.select(node, region) {
                    continue;
                }
                for (rows, value) in lengths.iter().zip(saved.iter_mut()) {
                    region.rows = rows.get();
                    *value += profile.savings_us(node, region);
                }
            }
        };
        let mut baseline = vec![0.; lengths.len()];
        score(self.tile_rows, &mut baseline);
        let mut trial = vec![0.; lengths.len()];
        let mut best = baseline.iter().sum::<f64>();
        let mut choice = None;
        for width in caps {
            score(width, &mut trial);
            let saved = trial.iter().sum::<f64>();
            if saved > best && trial.iter().zip(&baseline).all(|(a, b)| a >= b) {
                best = saved;
                choice = Some(width);
            }
        }
        Ok(choice)
    }

    /// Pick a single width before compiling the graph when there is no
    /// budget for another trial. Only replace the baseline if launches and
    /// executed rows are both no worse and at least one strictly improves.
    /// Actual admission and measured latency still depend on the graph.
    pub fn preferred_prefill_tile(
        self,
        rows: NonZeroUsize,
        max_rows: NonZeroUsize,
    ) -> Result<NonZeroUsize> {
        let candidates = self.prefill_tile_candidates(rows, max_rows, NonZeroUsize::MIN)?;
        let rows = rows.get();
        let baseline = self.tile_rows.get();
        let launches = rows.div_ceil(baseline);
        let executed = executed_rows(rows, baseline, false);
        // The frontier has one minimum-padding width per launch count.
        // Visit the fewest launches first.
        Ok(candidates
            .into_iter()
            .rev()
            .find(|tile| {
                rows.div_ceil(tile.get()) <= launches
                    && executed_rows(rows, tile.get(), false) <= executed
            })
            .unwrap_or(self.tile_rows))
    }

    /// Use the exact prompt length for a single launch and aligned widths
    /// for multiple launches. The caller re-estimates graph offers before
    /// choosing which placements to measure under its residency budget.
    /// Keep distinct launch counts until at least `probes` alternatives
    /// dominate every remaining schedule in both dispatches and padding.
    pub fn prefill_tile_candidates(
        self,
        rows: NonZeroUsize,
        max_rows: NonZeroUsize,
        probes: NonZeroUsize,
    ) -> Result<Vec<NonZeroUsize>> {
        self.validate()?;
        Self::validate_prefill_tile_limit(max_rows)?;
        let rows = rows.get();
        if rows > i32::MAX as usize {
            return Err(error(format!(
                "invalid prefill rows {rows}. Use a signed 32-bit prompt length"
            )));
        }
        let mut widths = Vec::new();
        if self.min_rows.get() == 1 || rows < self.min_rows.get() {
            return Ok(widths);
        }
        let baseline = self.tile_rows.get();
        let launches = rows.div_ceil(baseline);
        let padded = executed_rows(rows, baseline, false);
        let groups = rows.div_ceil(TILE_GROUP);
        let mut last = (max_rows.get() / TILE_GROUP).min(groups);
        // Visit distinct launch counts in increasing order. Track the
        // smallest padding totals seen so far, with the worst at the root.
        // Never allocate from the user limit alone.
        let mut best = std::collections::BinaryHeap::new();
        let floor = groups * TILE_GROUP;
        while last > 0 {
            let full_tiles = (groups - 1) / last;
            if full_tiles > 0 && full_tiles + 1 >= launches && padded <= floor {
                break;
            }
            let first = (groups - 1) / (full_tiles + 1) + 1;
            // A single launch needs no tail procedure. Its full width can
            // match the prompt exactly. Admission checks dense output layouts.
            let tile = if full_tiles == 0 {
                rows
            } else {
                best_width(groups, first, last) * TILE_GROUP
            };
            let executed = executed_rows(rows, tile, false);
            if (full_tiles + 1 < launches || executed < padded)
                && (best.len() < probes.get() || best.peek().is_some_and(|&worst| executed < worst))
            {
                widths.push(NonZeroUsize::new(tile).unwrap());
                best.push(executed);
                if best.len() > probes.get() {
                    best.pop();
                }
                if best.len() == probes.get() && best.peek().is_some_and(|&worst| worst <= floor) {
                    break;
                }
            }
            last = first - 1;
        }
        widths.reverse();
        Ok(widths)
    }
}

impl Region {
    pub(super) fn from_graph(g: &Graph, node: &Node, rows: usize) -> Option<Self> {
        if chain::matches(node) {
            use nxrt_ir::operator::Operator;
            let pair = chain::Pair::decode(g, node)?;
            return (rows == pair.region.rows).then_some(pair.region);
        }
        let depth = if dense_projection(node).is_some() {
            *g.initializer(node.inputs().get(1).copied().flatten()?)?
                .dims()
                .first()?
        } else if node.op_type == nxrt_ir::packed_matmul::HALF_OP {
            Self::half_shape(node)?[1]
        } else {
            usize::try_from(node.attr("K")?.as_int()?).ok()?
        };
        let mut shapes = vec![vec![rows, depth]];
        // Preserve optional bias positions in interleaved multi-projections.
        for slot in &node.inputs()[1..] {
            shapes.push(
                slot.and_then(|id| {
                    g.initializer(id).map(|w| w.dims().to_vec()).or_else(|| {
                        g.value(id)
                            .shape()
                            .iter()
                            .map(|dim| dim.as_static())
                            .collect::<Option<Vec<_>>>()
                    })
                })
                .unwrap_or_default(),
            );
        }

        Region::parse(node, &shapes)
    }
}

impl Profile {
    /// A full tile amortizes dispatch over the most useful rows and
    /// incurs no padding. If it loses, shorter tails cannot recover.
    pub(super) fn can_accelerate_group(self, g: &Graph, node: &Node) -> bool {
        let Some(rows) = self
            .min_rows
            .get()
            .max(2)
            .checked_next_multiple_of(self.tile_rows.get())
        else {
            return false;
        };
        Region::from_graph(g, node, rows).is_some_and(|r| self.select(node, &r))
    }

    /// Keep accelerated projections visible when a larger host fusion would
    /// hide them. Mixed decode sessions retain the host's one-row fusions.
    pub(super) fn prefill_boundary(self) -> Option<nxrt_ir::graph_rewrite::FusionBoundary> {
        if !self.linear_prefill || self.min_rows.get() == 1 {
            return None;
        }
        Some(Arc::new(move |graph, source, replacement| {
            packed::prefill_candidate(graph, source)
                && self.can_accelerate_group(graph, source)
                && !self.candidate(graph, replacement)
        }))
    }

    /// Estimate independent, immutable regions from the actual optimized graph.
    /// The request supplies the concrete row count for a single prefill.
    pub fn estimate_regions(self, g: &Graph, rows: NonZeroUsize) -> Result<Vec<RegionEstimate>> {
        self.estimate_regions_with_pipeline_mix(g, rows, &[])
    }

    /// Keep baseline admission tied to the anchor graph. Price a shared
    /// second program across requests routed to this provider, counting
    /// host-only regions as zero and charging unpaired launches. Empty
    /// demand means only the anchor length is known.
    pub fn estimate_regions_with_pipeline_mix(
        self,
        g: &Graph,
        rows: NonZeroUsize,
        mix: &[(NonZeroUsize, std::num::NonZeroU32)],
    ) -> Result<Vec<RegionEstimate>> {
        self.validate()?;
        if let Some((bad, _)) = mix
            .iter()
            .find(|(n, _)| n.get() < 2 || n.get() > i32::MAX as usize)
        {
            return Err(error(format!(
                "invalid pipeline prompt length {bad}. Supply multi-token lengths within the signed 32-bit row limit"
            )));
        }
        let mass: f64 = mix.iter().map(|(_, w)| f64::from(w.get())).sum();
        let mut regions = Vec::new();
        for (id, node) in g.nodes().iter() {
            if !self.candidate(g, node) {
                continue;
            }
            let Some(mut region) = Region::from_graph(g, node, rows.get()) else {
                continue;
            };
            let prefill_saved_us = self.savings_us(node, &region);
            let pipeline_saved_us =
                if prefill_saved_us <= 0. || self.feed_forward(&region).is_none() {
                    0.
                } else if mix.is_empty() {
                    self.pipeline_saved_us(&region)
                } else {
                    let mut total = 0.;
                    for &(length, weight) in mix {
                        region.rows = length.get();
                        if self.select(node, &region) {
                            total += f64::from(weight.get()) * self.pipeline_delta_us(&region);
                        }
                    }
                    (total / mass).max(0.)
                };
            region.rows = 1;
            let decode_saved_us = self.savings_us(node, &region);
            if prefill_saved_us > 0. || decode_saved_us > 0. {
                let weight_bytes = NonZeroUsize::new(region.parameters() * 2)
                    .ok_or_else(|| error("empty projection region in residency plan"))?;
                regions.push(RegionEstimate {
                    node: id,
                    weight_bytes,
                    prefill_saved_us,
                    decode_saved_us,
                    pipeline_saved_us,
                });
            }
        }
        regions.sort_by_key(|r| r.node.0);
        Ok(regions)
    }
}

/// One handle per provider, optionally sharing a runtime budget with peers
/// that also share the same immutable program pool.
#[derive(Default)]
pub struct Admission {
    selected: OnceLock<HashMap<NodeId, Slot>>,
    pub(super) runtime: Option<Arc<RuntimeBudget>>,
}
#[derive(Clone, Copy)]
struct PipelineOffer {
    pub rank: usize,
    pub saved_us: f64,
}

pub(super) struct Slot {
    pipeline: Option<PipelineOffer>,
    bytes: usize,
    binding: OnceLock<BankKey>,
}
impl Slot {
    pub(super) fn pool_mode(
        &self,
        profile: Profile,
        region: &Region,
        counters: &Counters,
    ) -> Result<PoolMode> {
        // Binding fixes the executable for all later lengths and siblings.
        // Recheck physical eligibility, but keep the committed workload price.
        let Some((offer, split)) = self.pipeline.zip(profile.feed_forward(region)) else {
            return Ok(PoolMode::Shared);
        };
        counters
            .pipeline_candidates
            .lock()
            .map_err(|_| error("ANE pipeline estimates poisoned. Reload the session"))?
            .insert(offer.rank, offer.saved_us);
        Ok(PoolMode::Pipeline {
            rank: offer.rank,
            schedule: split.schedule(),
        })
    }
}

impl Admission {
    pub fn runtime(budget: Arc<RuntimeBudget>) -> Self {
        Self {
            runtime: Some(budget),
            selected: OnceLock::new(),
        }
    }

    pub fn commit<'a>(&self, selected: impl IntoIterator<Item = &'a RegionEstimate>) -> Result<()> {
        if self.runtime.is_some() {
            return Err(error(
                "runtime ANE budget already configured. Omit fixed region assignments",
            ));
        }
        let mut slots = HashMap::new();
        let mut candidates = Vec::new();
        for region in selected {
            if !region.pipeline_saved_us.is_finite() || region.pipeline_saved_us < 0. {
                return Err(error(format!(
                    "invalid ANE pipeline saving {} us for {:?}. Recompute offers with a finite nonnegative estimate",
                    region.pipeline_saved_us, region.node
                )));
            }
            if region.pipeline_saved_us > 0. {
                candidates.push((region.node, region.pipeline_saved_us));
            }
            if slots
                .insert(
                    region.node,
                    Slot {
                        pipeline: None,
                        bytes: region.weight_bytes.get(),
                        binding: OnceLock::new(),
                    },
                )
                .is_some()
            {
                return Err(error(format!(
                    "duplicate ANE placement for {:?}; submit each region once",
                    region.node
                )));
            }
        }
        // Rank only funded banks. A replay can bind nodes in a different
        // order than calibration without changing which grants they get.
        for (rank, (id, gain)) in parallel::ranked(candidates).enumerate() {
            slots.get_mut(&id).expect("selected candidate").pipeline = Some(PipelineOffer {
                rank,
                saved_us: gain,
            });
        }
        self.selected.set(slots).map_err(|_| {
            error("ANE placement is already committed; open another session to change it")
        })
    }
    /// Check that every scheduled region was bound to its weights. Use after
    /// the representative prefill and decode workload has run successfully.
    pub fn verify_bindings(&self) -> Result<()> {
        let slots = self
            .selected
            .get()
            .ok_or_else(|| error("cannot verify uncommitted ANE placement"))?;
        for (node, slot) in slots {
            if slot.binding.get().is_none() {
                return Err(error(format!(
                    "scheduled ANE node {node:?} was never bound; verify the graph, phase lengths and selection profile"
                )));
            }
        }
        Ok(())
    }
    pub(super) fn bind(&self, node: NodeId, bytes: usize, key: &BankKey) -> Result<Option<&Slot>> {
        let slots = self.selected.get().ok_or_else(|| {
            error("ANE placement is pending; commit the selected regions before forwarding")
        })?;
        let Some(slot) = slots.get(&node) else {
            return Ok(None);
        };
        if slot.bytes != bytes || slot.binding.get_or_init(|| key.clone()) != key {
            return Err(error(format!(
                "ANE placement for {node:?} no longer matches its immutable bank; replan for this graph"
            )));
        }
        Ok(Some(slot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tile_proposals_trade_dispatches_against_padded_rows() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        assert!(
            p.prefill_tile_candidates(nz(449), nz(256), nz(1))?
                .is_empty()
        );
        p.min_rows = nz(2);
        // 160 runs 480 rows in three launches, 256 runs 512 in two.
        assert_eq!(
            p.prefill_tile_candidates(nz(449), nz(256), nz(1))?,
            [nz(160), nz(256)]
        );
        // Even if the baseline already fits, its tail may be padded.
        assert_eq!(p.prefill_tile_candidates(nz(84), nz(256), nz(1))?, [nz(84)]);
        assert!(
            p.prefill_tile_candidates(nz(96), nz(256), nz(1))?
                .is_empty()
        );
        assert!(p.prefill_tile_candidates(nz(84), nz(255), nz(1)).is_err());
        Ok(())
    }

    #[test]
    fn single_trial_tile_never_trades_launches_for_padding() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.tile_rows = nz(128);
        assert_eq!(p.preferred_prefill_tile(nz(150), nz(256))?, nz(128));
        p.min_rows = nz(2);
        assert_eq!(p.preferred_prefill_tile(nz(150), nz(256))?, nz(150));
        // Two launches at 256 would process 512 rows. Three at 160
        // cover the same 480 rows as four launches at the baseline.
        assert_eq!(p.preferred_prefill_tile(nz(449), nz(256))?, nz(160));
        p.tile_rows = nz(256);
        assert_eq!(p.preferred_prefill_tile(nz(449), nz(160))?, nz(256));
        assert_eq!(p.preferred_prefill_tile(nz(480), nz(288))?, nz(288));
        assert!(p.preferred_prefill_tile(nz(150), nz(255)).is_err());
        for baseline in [96, 128, 224, 320] {
            p.tile_rows = nz(baseline);
            for rows in (2usize..=1024).step_by(13) {
                let cost = |tile| (rows.div_ceil(tile), executed_rows(rows, tile, false));
                let (calls, work) = cost(baseline);
                for cap in [96, 192, 288, 480] {
                    let expected = (TILE_GROUP..=cap)
                        .step_by(TILE_GROUP)
                        .map(|tile| tile.min(rows))
                        .filter(|&tile| {
                            let (n, padded) = cost(tile);
                            n <= calls && padded <= work && (n, padded) != (calls, work)
                        })
                        .min_by_key(|&tile| cost(tile))
                        .unwrap_or(baseline);
                    assert_eq!(
                        p.preferred_prefill_tile(nz(rows), nz(cap))?.get(),
                        expected,
                        "baseline={baseline} rows={rows} cap={cap}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tile_shortlist_keeps_exact_and_aligned_launch_options() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        let widths = |k| p.prefill_tile_candidates(nz(460), nz(480), nz(k));
        assert_eq!(widths(1)?, [nz(460)]);
        assert_eq!(widths(2)?, [nz(288), nz(460)]);
        assert_eq!(widths(usize::MAX)?, [nz(160), nz(288), nz(460)]);
        Ok(())
    }

    #[test]
    fn shortlist_preserves_the_cheapest_distinct_dispatch_counts() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        for rows in (33usize..=2048).step_by(31) {
            for cap in [160, 256, 480, 1024] {
                for limit in 1..=3 {
                    let widths = p.prefill_tile_candidates(nz(rows), nz(cap), nz(limit))?;
                    for launch_cost in [1, 20, 100] {
                        let cost = |tile| {
                            rows.div_ceil(tile) * launch_cost + executed_rows(rows, tile, false)
                        };
                        let baseline = cost(p.tile_rows.get());
                        let mut all = std::collections::BTreeMap::new();
                        for tile in (TILE_GROUP..=cap)
                            .step_by(TILE_GROUP)
                            .map(|tile| tile.min(rows))
                        {
                            let best = all.entry(rows.div_ceil(tile)).or_insert(baseline);
                            *best = (*best).min(cost(tile));
                        }
                        let mut expected: Vec<_> =
                            all.into_values().filter(|&c| c < baseline).collect();
                        let mut actual: Vec<_> = widths
                            .iter()
                            .map(|w| cost(w.get()))
                            .filter(|&c| c < baseline)
                            .collect();
                        for costs in [&mut actual, &mut expected] {
                            costs.sort_unstable();
                            costs.truncate(limit);
                        }
                        assert_eq!(actual, expected, "rows={rows}, cap={cap}, limit={limit}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn balanced_tail_avoids_a_redundant_tile_probe() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        p.tile_rows = nz(224);
        // The existing 192 + 64 schedule now matches two 128-row launches.
        assert!(
            p.prefill_tile_candidates(nz(247), nz(224), nz(1))?
                .is_empty()
        );
        // The wider cap can still eliminate a launch.
        assert_eq!(
            p.prefill_tile_candidates(nz(247), nz(256), nz(1))?,
            [nz(247)]
        );
        Ok(())
    }

    #[test]
    fn wider_tile_can_save_a_padded_tail_at_the_same_launch_count() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        p.tile_rows = nz(256);
        for rows in [449, 480] {
            assert_eq!(
                p.prefill_tile_candidates(nz(rows), nz(288), nz(1))?,
                [nz(288)]
            );
            assert_eq!(executed_rows(rows, 256, false), 512);
            assert_eq!(executed_rows(rows, 288, false), 480);
        }
        Ok(())
    }

    #[test]
    fn candidates_preserve_the_best_compute_cost_for_each_bank() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        for rows in [33usize, 145, 379, 449, 480, 987, 4097] {
            for cap in [64, 256, 288, 1024] {
                let widths = p.prefill_tile_candidates(nz(rows), nz(cap), nz(1))?;
                for bytes in [1_000_000., 100_000_000.] {
                    let cost = |tile| {
                        p.dispatch_us * rows.div_ceil(tile) as f64
                            + executed_rows(rows, tile, false) as f64 * bytes
                                / (p.ane_gflops * 1000.)
                    };
                    let baseline = cost(p.tile_rows.get());
                    let best = widths
                        .iter()
                        .map(|w| cost(w.get()))
                        .fold(baseline, f64::min);
                    let exhaustive = (TILE_GROUP..=cap)
                        .step_by(TILE_GROUP)
                        .map(|tile| cost(tile.min(rows)))
                        .fold(baseline, f64::min);
                    assert_eq!(best, exhaustive, "rows={rows}, cap={cap}, bytes={bytes}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn quotient_search_matches_exhaustive_procedure_selection() {
        for groups in 1..=256 {
            let rows = (groups - 1) * TILE_GROUP + 1;
            let mut first = 1;
            let mut expected = (usize::MAX, first);
            for last in 1..=groups {
                let full_tiles = (groups - 1) / last;
                if (groups - 1) / first != full_tiles {
                    first = last;
                    expected = (usize::MAX, first);
                }
                expected = expected.min((executed_rows(rows, last * TILE_GROUP, false), last));
                assert_eq!(
                    best_width(groups, first, last),
                    expected.1,
                    "groups={groups}, interval={first}..={last}"
                );
            }
        }
    }

    #[test]
    fn dense_matmul_requires_a_constant_matrix_and_preserves_column_order() -> Result<()> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([2, 64, 1024]));
        let w = g.create_named_value("w", DataType::Float32, nxrt_ir::static_shape([1024, 512]));
        let y = g.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([2, 64, 512]));
        let id = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        let p = Profile {
            linear_prefill: true,
            ..super::super::tests::profile()
        };
        assert!(!p.candidate(&g, g.node(id)));
        g.set_initializer(
            w,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1024, 512],
                vec![0; 1024 * 512 * 4],
            ))),
        );
        assert!(p.candidate(&g, g.node(id)));
        let r = Region::from_graph(&g, g.node(id), 128).unwrap();
        assert_eq!((r.k, r.n, r.rows), (1024, 512, 128));
        assert!(Region::parse(g.node(id), &[vec![128, 1024], vec![1, 1024, 512]]).is_none());
        assert!(Region::parse(g.node(id), &[vec![128, 1023], vec![1024, 512]]).is_none());
        assert!(
            Region::parse(
                g.node(id),
                &[vec![64, MAX_CHANNELS], vec![MAX_CHANNELS, 2048]]
            )
            .is_none()
        );
        g.add_input(w);
        assert!(!p.candidate(&g, g.node(id)));
        let bytes: Vec<_> = (0..12).flat_map(|x| (x as f32).to_le_bytes()).collect();
        let selected = dense_columns(&bytes, 3, 4, 1..3)?;
        assert_eq!(
            selected.into_iter().map(f16::to_f32).collect::<Vec<_>>(),
            [1., 5., 9., 2., 6., 10.]
        );
        assert!(dense_columns(&bytes[1..], 3, 4, 1..3).is_err());
        Ok(())
    }

    fn half_graph() -> (Graph, NodeId) {
        let mut g = Graph::new();
        g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([128, 1024]));
        let w = g.create_named_value("w", DataType::Float16, nxrt_ir::static_shape([512, 1024]));
        let y = g.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([128, 512]));
        let mut op = Node::new(NodeId(0), HALF_OP, vec![Some(x), Some(w)], vec![y])
            .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        op.attributes
            .insert("shape".into(), Attribute::Ints(vec![512, 1024]));
        op.attributes.insert(
            "weight_dtype".into(),
            Attribute::Int(DataType::Float16 as i64),
        );
        let id = g.insert_node(op);
        (g, id)
    }

    fn bind_half(g: &mut Graph, id: NodeId) {
        let w = g.node(id).inputs()[1].unwrap();
        let mut bytes = vec![0; 512 * 1024 * 2];
        for (i, row) in bytes.chunks_exact_mut(2048).enumerate() {
            let offset = 2 * (1023 - i);
            row[offset..offset + 2].copy_from_slice(&f16::ONE.to_le_bytes());
        }
        g.set_initializer(
            w,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
                name: None,
                dtype: DataType::Float16,
                dims: vec![512, 1024],
                data: bytes.into(),
                strings: Default::default(),
            })),
        );
    }

    #[test]
    fn half_prefill_requires_native_storage_and_prices_the_original_bank() -> Result<()> {
        let (mut g, id) = half_graph();
        let mut p = Profile {
            linear_prefill: true,
            ..super::super::tests::profile()
        };
        let rows = NonZeroUsize::new(128).unwrap();
        assert!(p.estimate_regions(&g, rows)?.is_empty());
        bind_half(&mut g, id);
        let estimates = p.estimate_regions(&g, rows)?;
        assert_eq!(estimates.len(), 1);
        assert_eq!(estimates[0].weight_bytes.get(), 1024 * 512 * 2);
        assert_eq!(estimates[0].decode_saved_us, 0.);
        assert!(p.estimate_regions(&g, NonZeroUsize::MIN)?.is_empty());
        p.max_program_bytes = 1024 * 512 * 2 - 1;
        assert!(p.estimate_regions(&g, rows)?.is_empty());
        let shapes = [vec![2, 64, 1024], vec![512, 1024]];
        assert_eq!(Region::parse(g.node(id), &shapes).unwrap().rows, 128);
        assert!(Region::parse(g.node(id), &[vec![128, 1024], vec![1024, 512]]).is_none());
        for (key, value) in [
            ("weight_dtype", DataType::BFloat16 as i64),
            ("output_dtype", DataType::Float16 as i64),
            ("transpose", 1),
        ] {
            let mut node = g.node(id).clone();
            node.attributes.insert(key.into(), Attribute::Int(value));
            assert!(Region::parse(&node, &shapes).is_none());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Apple Neural Engine"]
    fn half_prefill_uses_transposed_initializer_with_blockwise_enabled() -> Result<()> {
        let (mut g, id) = half_graph();
        bind_half(&mut g, id);
        check_projection(&g, id, [512, 1024], 1, 0)
    }

    #[test]
    #[ignore = "requires an Apple Neural Engine"]
    fn dense_matmul_shares_input_and_joins_two_column_banks() -> Result<()> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let x = g.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([128, 1024]));
        let w = g.create_named_value("w", DataType::Float32, nxrt_ir::static_shape([1024, 512]));
        let y = g.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([128, 512]));
        let mut weights = vec![0f32; 1024 * 512];
        for i in 0..512 {
            weights[(1023 - i) * 512 + i] = 1.;
        }
        g.set_initializer(
            w,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![1024, 512],
                bytemuck::cast_slice(&weights).to_vec(),
            ))),
        );
        let id = g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(w)],
            vec![y],
        ));
        let pairs = usize::from(crate::engine_count()?.get() > 1);
        check_projection(&g, id, [1024, 512], 29, pairs)?;
        let bias = g.create_named_value("bias", DataType::Float32, nxrt_ir::static_shape([512]));
        let offsets = (0..512).map(|i| (i % 11) as f32).collect::<Vec<_>>();
        g.set_initializer(
            bias,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![512],
                bytemuck::cast_slice(&offsets).to_vec(),
            ))),
        );
        let inputs = vec![Some(x), Some(w), Some(bias)];
        g.replace_node(id, Node::new(id, "Gemm", inputs.clone(), vec![y]));
        check_projection(&g, id, [1024, 512], 29, pairs)?;
        g.set_opset_import("com.microsoft", 1);
        g.replace_node(
            id,
            Node::new(id, "FusedMatMulBias", inputs, vec![y]).with_domain("com.microsoft"),
        );
        check_projection(&g, id, [1024, 512], 1, pairs)
    }

    fn check_projection(
        g: &Graph,
        id: NodeId,
        dims: [usize; 2],
        opset: u64,
        pairs: usize,
    ) -> Result<()> {
        let node = g.node(id);
        let provider = MixedPrecisionProvider::new(
            Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            Profile {
                linear_prefill: true,
                dispatch_us: 1.,
                staging_gb_s: 1000.,
                ..super::super::tests::profile()
            },
        )?
        .with_blockwise_weights()
        .with_parallel_projection_budget(ProjectionBudget::Extra(1));
        let mut shapes = vec![vec![128, 1024], dims.to_vec()];
        let mut flags = vec![false, true];
        if node.inputs().len() == 3 {
            shapes.push(vec![512]);
            flags.push(true);
        }
        let mut kernel = provider.get_graph_kernel(
            ep::GraphKernelRequest {
                graph: g,
                node,
                inputs: node.inputs(),
                scope: ep::GraphKernelScope::Unscoped,
                execution_resources: None,
                initializer_resolver: None,
            },
            &shapes,
            opset,
        )?;
        kernel.set_constant_inputs(&flags);
        let data: Vec<_> = (0..128 * 1024).map(|i| (i % 251) as f32).collect();
        let mut out = vec![f32::NAN; 128 * 512];
        let x = TensorView::new(
            ep::DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &[128, 1024],
            &[1024, 1],
            DeviceId::cpu(),
        );
        let nxrt_ir::WeightRef::Inline(w) = g.initializer(node.inputs()[1].unwrap()).unwrap()
        else {
            unreachable!()
        };
        let strides = [dims[1] as i64, 1];
        let bank = TensorView::new(
            ep::DevicePtr(w.data.as_ptr().cast()),
            w.dtype,
            &dims,
            &strides,
            DeviceId::cpu(),
        );
        let y = TensorMut::new(
            ep::DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &[128, 512],
            &[512, 1],
            DeviceId::cpu(),
        );
        let mut args = vec![x, bank];
        if let Some(Some(b)) = node.inputs().get(2) {
            let nxrt_ir::WeightRef::Inline(bias) = g.initializer(*b).unwrap() else {
                unreachable!()
            };
            args.push(TensorView::new(
                ep::DevicePtr(bias.data.as_ptr().cast()),
                DataType::Float32,
                &[512],
                &[1],
                DeviceId::cpu(),
            ));
        }
        kernel.execute(&args, &mut [y])?;
        assert_eq!(provider.counters().parallel_projection_pairs(), pairs);
        assert!(provider.counters().snapshot().1 > 0);
        for (i, &v) in out.iter().enumerate() {
            let shift = if args.len() == 3 {
                (i % 512 % 11) as f32
            } else {
                0.
            };
            assert_eq!(v, data[i / 512 * 1024 + 1023 - i % 512] + shift);
        }
        Ok(())
    }

    fn linear_graph() -> (Graph, NodeId) {
        let mut g = Graph::new();
        g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([128, 1024]));
        let w = g.create_named_value("w", DataType::Uint8, nxrt_ir::static_shape([1024, 32, 18]));
        let y = g.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([128, 1024]));
        let mut op = Node::new(
            NodeId(0),
            "BlockQuantizedMatMul",
            vec![Some(x), Some(w)],
            vec![y],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        op.attributes.insert("K".into(), Attribute::Int(1024));
        op.attributes.insert("N".into(), Attribute::Int(1024));
        op.attributes
            .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
        let id = g.insert_node(op);
        (g, id)
    }

    fn bind_linear(g: &mut Graph, id: NodeId) {
        let w = g.node(id).inputs()[1].unwrap();
        g.set_initializer(
            w,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
                name: None,
                dtype: DataType::Uint8,
                dims: vec![1024, 32, 18],
                data: vec![0; 1024 * 32 * 18].into(),
                strings: Default::default(),
            })),
        );
    }

    #[test]
    fn workload_prices_both_prompts_and_preserves_the_baseline_on_ties() -> Result<()> {
        let (mut graph, id) = linear_graph();
        bind_linear(&mut graph, id);
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = Profile {
            linear_prefill: true,
            min_rows: nz(2),
            dispatch_us: 8.,
            ..super::super::tests::profile()
        };
        let cap = nz(480);
        let long = nz(460);
        let short = nz(63);
        let widths = p.workload_tile_candidates(&[short, long], cap)?;
        assert!(widths.contains(&short) && widths.contains(&long) && widths.contains(&nz(160)));
        assert!(!widths.contains(&p.tile_rows));
        assert_eq!(
            widths,
            p.workload_tile_candidates(&[long, short, long], cap)?
        );
        assert_eq!(p.workload_prefill_tile(&graph, &[long], cap)?, Some(long));
        // Three launches at width 160 trade 20 extra rows on the long
        // prompt for 64 fewer rows on the short one.
        for lengths in [[long, short], [short, long]] {
            assert_eq!(
                p.workload_prefill_tile(&graph, &lengths, cap)?,
                Some(nz(160))
            );
        }
        p.tile_rows = nz(160);
        assert_eq!(p.workload_prefill_tile(&graph, &[long, short], cap)?, None);
        // Repeating the long prompt makes the aggregated saving positive,
        // but widening to 460 would double the peer's executed rows.
        assert_eq!(
            p.workload_prefill_tile(&graph, &[long, short, long], cap)?,
            None
        );
        assert!(
            p.workload_prefill_tile(&graph, &[long, nz(1)], cap)
                .is_err()
        );
        assert!(p.workload_prefill_tile(&graph, &[long], nz(129)).is_err());
        p.max_program_bytes = 1;
        assert_eq!(p.workload_prefill_tile(&graph, &[long], cap)?, None);
        Ok(())
    }

    fn pair_profile() -> Profile {
        Profile {
            linear_prefill: true,
            min_rows: std::num::NonZeroUsize::new(2).unwrap(),
            host_gflops: 50.,
            ..super::super::tests::profile()
        }
    }

    fn pair_graph(visible: bool, activated: bool) -> (Graph, NodeId) {
        let (mut g, up) = linear_graph();
        bind_linear(&mut g, up);
        g.add_input(g.node(up).inputs()[0].unwrap());
        let mid = g.node(up).outputs()[0].unwrap();
        if visible {
            g.add_output(mid);
        }
        if activated {
            g.node_mut(up)
                .attributes_mut()
                .insert("epilogue".into(), Attribute::String(b"gelu_erf".to_vec()));
        }
        let (other, down) = half_graph();
        let mut node = other.node(down).clone();
        let w = g.create_named_value(
            "down",
            DataType::Float16,
            nxrt_ir::static_shape([512, 1024]),
        );
        let y = g.create_named_value("z", DataType::Float32, nxrt_ir::static_shape([128, 512]));
        node.set_inputs(vec![Some(mid), Some(w)]);
        node.set_outputs(vec![Some(y)]);
        let down = g.insert_node(node);
        bind_half(&mut g, down);
        g.add_output(y);

        (g, up)
    }

    #[cfg(feature = "fusion-ablation")]
    #[test]
    #[ignore = "requires Apple Neural Engine"]
    fn reloaded_pair_matches_unfused_ane() -> Result<()> {
        crate::engine_count()?;
        check_reloaded_pair(true);
        Ok(())
    }

    #[cfg(feature = "fusion-ablation")]
    #[test]
    fn pair_rule_changes_only_enabled_graph() {
        check_reloaded_pair(false);
    }

    #[cfg(feature = "fusion-ablation")]
    fn check_reloaded_pair(execute: bool) {
        use nxrt_optimizer::ablation::Ablation;
        use nxrt_session::{InferenceSession, Tensor};
        let rule = crate::fusion::Rules::AneFuseActivatedProjectionPair;
        let mut outputs = Vec::new();
        for enabled in [false, true] {
            let (mut g, up) = pair_graph(false, true);
            // Q4_0 identity. An all-zero fixture would hide a missing epilogue
            // or a wrong down-projection row.
            let w = g.node(up).inputs()[1].unwrap();
            let mut data = vec![0x88u8; 1024 * 32 * 18];
            for (i, block) in data.chunks_exact_mut(18).enumerate() {
                block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
                let col = i / 32;
                if i % 32 == col / 32 {
                    block[2 + col % 16] += if col % 32 < 16 { 1 } else { 16 };
                }
            }
            g.set_initializer(
                w,
                nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
                    name: None,
                    dtype: DataType::Uint8,
                    dims: vec![1024, 32, 18],
                    data: data.into(),
                    strings: Default::default(),
                })),
            );
            let mut policy = Ablation::default().observed();
            if !enabled {
                policy = policy.without_exact([rule.clone()]);
            }
            let profile = pair_profile();
            let provider = super::super::replay::provider(profile, policy.clone());
            for pass in provider
                .custom_passes()
                .into_iter()
                .filter(|p| p.name() == "FuseActivatedProjectionPair")
            {
                pass.run(&mut g, &nxrt_ir::graph_rewrite::PassContext::new())
                    .unwrap();
            }
            let counts = &policy.snapshot()[&rule];
            assert_eq!(
                (counts.changed, counts.skipped),
                if enabled { (1, 0) } else { (0, 1) }
            );
            let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap();
            drop(provider);
            drop(policy);
            let provider = super::super::replay::reopen(profile);
            drop(g);
            let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
            drop(bytes);
            assert_eq!(graph.num_nodes(), if enabled { 1 } else { 2 });
            let ids = provider.claim_graph(&graph).unwrap();
            assert_eq!(ids.len(), graph.num_nodes());
            if enabled {
                let n = graph.node(ids[0]);
                assert!(!n.has_runtime_artifact());
                let op = chain::select(&graph, n, profile).unwrap();
                let mut rejected = profile;
                rejected.max_program_bytes = 1;
                assert!(chain::select(&graph, n, rejected).is_none());
                assert_eq!((op.region.rows, op.region.k, op.region.n), (128, 1024, 512));
            }
            if !execute {
                continue;
            }
            let mut session = InferenceSession::builder()
                .model_graph(graph, Arc::new(nxrt_loader::WeightStore::new()))
                .execution_provider(provider.clone())
                .build()
                .unwrap();
            assert_eq!(
                session.whole_native_graph().unwrap().num_nodes(),
                if enabled { 1 } else { 2 }
            );
            let data: Vec<_> = (0..128 * 1024)
                .map(|i| ((i % 13) as f32 - 6.) * 0.5)
                .collect();
            let input = Tensor::from_f32(&[128, 1024], &data).unwrap();
            let out = session.run(&[("x", &input)]).unwrap()[0].to_vec_f32();
            assert_eq!(out.len(), 128 * 512);
            assert_eq!(
                provider.counters().snapshot().1,
                if enabled { 1 } else { 2 }
            );
            // Exact Gaussian CDF GELU at -3, -2.5, ..., 3, rounded
            // independently of both the ANE implementation and CPU EP.
            let gelu = [
                -0.00404969,
                -0.01552416,
                -0.04550026,
                -0.1002108,
                -0.15865525,
                -0.15426877,
                0.,
                0.34573123,
                0.84134475,
                1.3997892,
                1.95449974,
                2.48447584,
                2.99595031,
            ];
            for (i, &v) in out.iter().enumerate() {
                let index = i / 512 * 1024 + 1023 - i % 512;
                let expected: f64 = gelu[index % gelu.len()];
                assert!(
                    (f64::from(v) - expected).abs() < 0.003,
                    "enabled={enabled} output[{i}] {v} vs {expected}"
                );
            }
            outputs.push(out);
        }
        if !execute {
            return;
        }
        for (a, b) in outputs[0].iter().zip(&outputs[1]) {
            assert!((a - b).abs() < 0.004, "{a} vs {b}");
        }
    }

    #[test]
    fn projection_pair_requires_private_static_activated_input() {
        let profile = pair_profile();
        for (visible, activated, budget) in [
            (true, true, true),
            (false, false, true),
            (false, true, false),
            (false, true, true),
        ] {
            let (mut g, up) = pair_graph(visible, activated);
            let mut p = profile;
            if !budget {
                p.max_program_bytes = 2 * 1024 * 1024;
            }
            chain::Fuse(p)
                .run(&mut g, &nxrt_ir::graph_rewrite::PassContext::new())
                .unwrap();
            if visible || !activated || !budget {
                assert_eq!(g.num_nodes(), 2);
            } else {
                assert_eq!(g.num_nodes(), 1);
                assert!(!g.node(up).has_runtime_artifact());
                let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap();
                drop(g);
                let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
                let y = g.outputs()[0];
                let up = g.value(y).producer().unwrap();
                assert!(p.candidate(&g, g.node(up)));
                let mut invalid = g.node(up).clone();
                invalid
                    .attributes
                    .insert("epilogue".into(), Attribute::String(b"none".to_vec()));
                assert!(!p.candidate(&g, &invalid));
                let mut invalid = g.node(up).clone();
                invalid.version = Some(2);
                assert!(!p.candidate(&g, &invalid));
                let mut invalid = g.clone();
                invalid.add_input(g.node(up).inputs()[2].unwrap());
                assert!(!p.candidate(&invalid, invalid.node(up)));
                let pair = chain::select(&g, g.node(up), p).unwrap();
                let shapes = pair
                    .shapes
                    .iter()
                    .map(|s| nxrt_ir::static_shape(s.iter().copied()))
                    .collect::<Vec<_>>();
                let d = [DataType::Float32, DataType::Uint8, DataType::Float16];
                let mut layouts = vec![TensorLayout::contiguous(); 3];
                assert!(chain::supports(g.node(up), p, &shapes, &d, &layouts));
                layouts[2] = TensorLayout::strided(vec![1, 512]);
                assert!(!chain::supports(g.node(up), p, &shapes, &d, &layouts));
                let region = Region::from_graph(&g, g.node(up), 128).unwrap();
                assert_eq!(
                    (region.k, region.n, region.parameters()),
                    (1024, 512, 1024 * 1536)
                );
                assert!(Region::from_graph(&g, g.node(up), 127).is_none());
                assert_eq!(
                    p.parallel_plan(&g, ProjectionBudget::Extra(1)),
                    (1, Default::default())
                );
                p.tile_rows = NonZeroUsize::new(32).unwrap();
                p.dispatch_us = 1.;
                p.staging_gb_s = 100.;
                assert_eq!(
                    p.parallel_plan(&g, ProjectionBudget::Extra(1)),
                    (1, [up].into())
                );
                assert_eq!(
                    p.parallel_plan(&g, ProjectionBudget::Extra(0)),
                    (0, Default::default())
                );
                for target in [0usize, 1, 2, 3] {
                    let spare = target.saturating_sub(1usize);
                    assert_eq!(
                        p.parallel_plan(&g, ProjectionBudget::Target(target)),
                        (
                            spare,
                            if spare > 0 {
                                [up].into()
                            } else {
                                Default::default()
                            }
                        )
                    );
                }
                assert_eq!(g.node(up).outputs(), [Some(y)]);
            }
        }
    }

    #[test]
    fn packed_epilogues_are_distinct_programs() {
        use crate::lower::Activation;
        let (mut g, id) = linear_graph();
        bind_linear(&mut g, id);
        let mut n = g.node(id).clone();
        for (name, expected) in [
            ("gelu_tanh", Activation::GeluTanh),
            ("gelu_erf", Activation::Gelu),
            ("silu", Activation::Silu),
        ] {
            n.attributes.insert(
                "epilogue".into(),
                Attribute::String(name.as_bytes().to_vec()),
            );
            let r = Region::from_graph(&g, &n, 128).unwrap();
            assert!(matches!(r.op, Operation::Activated{activation,..} if activation==expected));
        }
        n.attributes
            .insert("epilogue".into(), Attribute::String(b"unknown".to_vec()));
        assert!(Region::from_graph(&g, &n, 128).is_none());
    }

    #[test]
    fn biased_linear_prefill_preserves_bias_and_declines_other_arithmetic() -> Result<()> {
        let (mut g, id) = linear_graph();
        bind_linear(&mut g, id);
        let bias = g.create_named_value("bias", DataType::Float32, nxrt_ir::static_shape([1024]));
        let mut ports = g.node(id).inputs().to_vec();
        ports.push(Some(bias));
        g.set_node_inputs(id, ports);
        let mut op = g.node(id).clone();
        op.attributes.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"float32".to_vec()),
        );
        op.attributes
            .insert("block_layout_version".into(), Attribute::Int(1));
        let p = Profile {
            linear_prefill: true,
            ..super::super::tests::profile()
        };
        assert!(p.candidate(&g, &op));
        assert!(!packed::candidate(&g, &op));
        let region = Region::from_graph(&g, &op, 128).unwrap();
        assert!(p.select(&op, &region));
        assert_eq!(region.staged_width(&op), region.k);
        assert!(!p.select(&op, &Region::from_graph(&g, &op, 1).unwrap()));
        assert!(
            Region::parse(&op, &[vec![128, 1024], vec![1024, 32, 18], vec![1, 1024]]).is_none()
        );
        op.attributes
            .insert("epilogue".into(), Attribute::String(b"gelu_tanh".to_vec()));
        assert!(!p.candidate(&g, &op), "runtime bias cannot be captured");
        assert!(matches!(
            Region::from_graph(&g, &op, 128).unwrap().op,
            Operation::Activated { bias: true, .. }
        ));
        op.attributes.remove("epilogue");
        op.attributes
            .insert("block_layout_version".into(), Attribute::Int(2));
        assert!(Region::from_graph(&g, &op, 128).is_none());
        op.attributes.insert(
            "activation_arithmetic".into(),
            Attribute::String(b"q8_0".to_vec()),
        );
        assert!(Region::from_graph(&g, &op, 128).is_none());
        Ok(())
    }

    #[test]
    fn linear_offers_require_an_immutable_supported_bank_and_profitable_prefill() -> Result<()> {
        let (mut g, id) = linear_graph();
        let x = g.node(id).inputs()[0].unwrap();
        let y = g.node(id).outputs()[0].unwrap();
        let base = super::super::tests::profile();
        let mut p = Profile {
            linear_prefill: true,
            ..base
        };
        let rows = NonZeroUsize::new(128).unwrap();
        assert!(p.estimate_regions(&g, rows)?.is_empty());
        bind_linear(&mut g, id);
        assert!(p.prefill_boundary().is_none());
        let mut prefill = Profile {
            min_rows: NonZeroUsize::new(2).unwrap(),
            ..p
        };
        let fused = Node::new(NodeId(0), "OpaqueFusion", vec![Some(x)], vec![y]);
        let keep = prefill.prefill_boundary().unwrap();
        assert!(keep(&g, g.node(id), &fused));
        assert!(!keep(&g, g.node(id), g.node(id)));
        prefill.max_program_bytes = 1;
        assert!(!prefill.prefill_boundary().unwrap()(&g, g.node(id), &fused));
        prefill.linear_prefill = false;
        assert!(prefill.prefill_boundary().is_none());
        let mut peer = PackedTarget {
            provider: Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            host_gb_s: 40.,
            device_gb_s: 200.,
            dispatch_us: 200.,
            staging_gb_s: 20.,
        };
        assert!(!peer.preserve_boundary(&g, g.node(id)));
        peer.dispatch_us = 1.;
        assert!(peer.preserve_boundary(&g, g.node(id)));
        assert!(base.estimate_regions(&g, rows)?.is_empty());
        assert!(p.estimate_regions(&g, NonZeroUsize::MIN)?.is_empty());
        assert!(
            p.estimate_regions(&g, NonZeroUsize::new(2).unwrap())?
                .is_empty()
        );
        let offers = p.estimate_regions(&g, rows)?;
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].node, id);
        assert_eq!(offers[0].weight_bytes.get(), 2 * 1024 * 1024);
        assert!(offers[0].prefill_saved_us > 0.);
        assert_eq!(offers[0].decode_saved_us, 0.);
        p.max_program_bytes = offers[0].weight_bytes.get() - 1;
        assert!(p.estimate_regions(&g, rows)?.is_empty());
        Ok(())
    }

    #[test]
    fn runtime_prices_real_rows_and_charges_shared_banks_once() -> Result<()> {
        let (mut g, id) = linear_graph();
        bind_linear(&mut g, id);
        let p = Profile {
            min_rows: NonZeroUsize::new(2).unwrap(),
            linear_prefill: true,
            ..super::super::tests::profile()
        };
        let hits = Arc::new(AtomicUsize::new(0));
        let calls = hits.clone();
        let budget = RuntimeBudget::default();
        let cap = std::num::NonZeroU64::new(2 << 20).unwrap();
        budget.initialize(cap, move |bytes| {
            assert_eq!(bytes, cap.get());
            if calls.fetch_add(1, Ordering::Relaxed) == 0 {
                return Err("grant denied".into());
            }
            Ok(())
        });
        budget.initialize(cap, |_| panic!("sibling changed the primary grant"));
        let allows = |rows, peer: Option<&packed::Prefill>| {
            let n = g.node(id);
            budget.allows(&g, n, &Region::from_graph(&g, n, rows).unwrap(), p, peer)
        };
        let fast = packed::Prefill {
            target: PackedTarget {
                provider: Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
                host_gb_s: 40.,
                device_gb_s: 200.,
                dispatch_us: 1.,
                staging_gb_s: 200.,
            },
            gflops: 10000.,
            formats: &[Format::Q4_0],
        };
        assert!(!allows(2, None)?);
        assert!(!allows(128, Some(&fast))?);
        assert_eq!(hits.load(Ordering::Relaxed), 0);
        assert!(allows(128, None).is_err());
        std::thread::scope(|s| {
            for rows in [128, 256, 128, 384] {
                let f = &allows;
                s.spawn(move || assert!(f(rows, None).unwrap()));
            }
        });
        assert!(!allows(128, Some(&fast))?);
        assert_eq!(hits.load(Ordering::Relaxed), 2);
        let small = RuntimeBudget::default();
        small.initialize(std::num::NonZeroU64::MIN, |_| panic!("over budget"));
        let n = g.node(id);
        assert!(!small.allows(&g, n, &Region::from_graph(&g, n, 128).unwrap(), p, None)?);
        Ok(())
    }

    #[test]
    fn admission_is_one_shot_and_cannot_fund_another_mapping() {
        let handle = Admission::default();
        let offer = RegionEstimate {
            node: NodeId(2),
            weight_bytes: NonZeroUsize::new(32).unwrap(),
            prefill_saved_us: 1.,
            decode_saved_us: 1.,
            pipeline_saved_us: 0.,
        };
        let mut key = BankKey {
            banks: Box::new([(1, 16); 3]),
            op: Operation::SwiGlu {
                hidden: 3,
                formats: [Format::Q4_0; 3],
            },
            dimensions: [2, 4],
        };
        assert!(handle.bind(offer.node, 32, &key).is_err());
        for pipeline_saved_us in [f64::NAN, f64::INFINITY, -1.] {
            let invalid = RegionEstimate {
                pipeline_saved_us,
                ..offer.clone()
            };
            assert!(
                handle
                    .commit([&invalid])
                    .unwrap_err()
                    .to_string()
                    .contains("invalid ANE pipeline saving")
            );
        }
        assert!(handle.commit([&offer, &offer]).is_err());
        handle.commit([&offer]).unwrap();
        assert!(handle.verify_bindings().is_err());
        assert!(handle.commit([]).is_err());
        assert!(handle.bind(NodeId(0), 32, &key).unwrap().is_none());
        assert!(handle.bind(offer.node, 64, &key).is_err());
        assert!(handle.bind(offer.node, 32, &key).unwrap().is_some());
        handle.verify_bindings().unwrap();
        key.banks[0].0 = 7;
        assert!(handle.bind(offer.node, 32, &key).is_err());
    }
}
