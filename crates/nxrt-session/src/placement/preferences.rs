//! Rank complete, admitted covers of one governed Device and its Host.
//! Use selected partition ownership: the plugin facade binds Host tensors
//! even when a compiled region executes on a resident Device.
use super::*;

pub(super) struct CoverPreferences {
    kv: KvPlacementPreference,
    attention: Vec<NodeId>,
    memory_bias: Option<f32>,
    memory_first: bool,
    initializers: HashMap<ValueId, u64>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct PreferenceRank {
    time: Option<Duration>,
    misplaced_attention: usize,
    device_bytes: u64,
    pressure: f64,
}

impl CoverPreferences {
    pub(super) fn new(
        control: &PlacementControl,
        graph: &Graph,
        unassigned: &[NodeId],
        analyses: &HashMap<NodeId, NodeWorkloadAnalysis>,
        calibrated: bool,
        fixed_geometry: impl FnOnce() -> bool,
    ) -> Self {
        let (bias, kv) = control.effective_preferences();
        let attention = if kv == KvPlacementPreference::Auto {
            Vec::new()
        } else {
            unassigned
                .iter()
                .copied()
                .filter(|node| analyses[node].workload_class == WorkloadClass::Attention)
                .collect()
        };
        // Keep the default calibrated objective unchanged. Without rates
        // only a caller favoring memory can order footprints independently.
        let memory_bias = (!unassigned.is_empty()
            && bias != 0.5
            && bias < 1.0
            && (calibrated || bias < 0.5)
            && fixed_geometry())
        .then_some(bias);
        let initializers = if memory_bias.is_some() {
            graph
                .initializers()
                .iter()
                .map(|(&id, weight)| (id, initializer_storage_bytes(weight)))
                .collect()
        } else {
            HashMap::new()
        };
        Self {
            kv,
            attention,
            memory_bias,
            memory_first: memory_bias.is_some_and(|bias| bias == 0.0 || !calibrated),
            initializers,
        }
    }

    pub(super) fn rank(
        &self,
        plan: &HeterogeneousPlan,
        host: EpId,
        price: Option<&LoweredCoverCost>,
        analyses: &HashMap<NodeId, NodeWorkloadAnalysis>,
        budgets: &HashMap<EpId, Option<u64>>,
    ) -> PreferenceRank {
        // Pins and static cuts have already fixed every other owner. A
        // pinned mismatch cannot be repaired by probing more Device offers.
        let misplaced_attention = self
            .attention
            .iter()
            .filter(|node| {
                (plan.node_placement[node] == host)
                    != (self.kv == KvPlacementPreference::HostDynamic)
            })
            .count();
        let mut rank = PreferenceRank {
            misplaced_attention,
            time: price.and_then(LoweredCoverCost::comparable_time),
            ..Default::default()
        };
        if let Some(bias) = self.memory_bias {
            let mut footprint = ModeledFootprint::default();
            let mut ceiling = None;
            for region in plan
                .partitions
                .iter()
                .filter(|part| part.is_compiled_device())
            {
                ceiling = budgets[&region.ep];
                for node in &region.nodes {
                    footprint.include(&analyses[node], &self.initializers);
                }
            }
            rank.device_bytes = footprint.total_bytes(0);
            rank.pressure = memory_pressure(rank.device_bytes, ceiling, bias);
        }
        rank
    }

    pub(super) fn can_improve(&self, rank: &PreferenceRank) -> bool {
        rank.misplaced_attention > 0
            || (rank.device_bytes > 0
                && (self.memory_first || (self.memory_bias.is_some() && rank.time.is_some())))
    }

    // The last comparison may be a price tie-break within the preferred
    // KV class. Explain the final plan against the first admitted cover.
    pub(super) fn selection(
        &self,
        selected: &PreferenceRank,
        first: &PreferenceRank,
    ) -> RegionCoverSelection {
        let reason = self.replacement(selected, first);
        let by_cost = matches!(reason, Some(PlacementRationale::CheaperRegionCover));
        RegionCoverSelection {
            by_cost,
            preference: reason.filter(|_| !by_cost),
            ..Default::default()
        }
    }

    pub(super) fn replacement(
        &self,
        new: &PreferenceRank,
        winner: &PreferenceRank,
    ) -> Option<PlacementRationale> {
        if new.misplaced_attention != winner.misplaced_attention {
            return (new.misplaced_attention < winner.misplaced_attention).then_some(
                PlacementRationale::KvPlacementPolicy {
                    preference: self.kv,
                },
            );
        }
        let memory_policy = || {
            self.memory_bias
                .map(|bias| PlacementRationale::DeviceMemoryPreference {
                    device_bytes: new.device_bytes,
                    bias,
                })
        };
        if self.memory_first && new.device_bytes != winner.device_bytes {
            return if new.device_bytes < winner.device_bytes {
                memory_policy()
            } else {
                None
            };
        }
        let (candidate, current) = new.time.zip(winner.time)?;
        if new.pressure != winner.pressure {
            if candidate.as_secs_f64() * (1.0 + new.pressure)
                >= current.as_secs_f64() * (1.0 + winner.pressure)
            {
                return None;
            }
            if candidate >= current {
                return memory_policy();
            }
        }
        (candidate < current).then_some(PlacementRationale::CheaperRegionCover)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preferences(kv: KvPlacementPreference) -> CoverPreferences {
        CoverPreferences {
            kv,
            attention: Vec::new(),
            memory_bias: Some(0.25),
            memory_first: false,
            initializers: HashMap::new(),
        }
    }

    #[test]
    fn memory_pressure_preserves_raw_time_and_requires_complete_prices() {
        let policy = preferences(KvPlacementPreference::Auto);
        let host = PreferenceRank {
            time: Some(Duration::from_micros(150)),
            ..Default::default()
        };
        let device = PreferenceRank {
            device_bytes: 1024,
            pressure: memory_pressure(1024, Some(1024), 0.25),
            time: Some(Duration::from_micros(100)),
            ..Default::default()
        };
        assert!(matches!(
            policy.replacement(&host, &device),
            Some(PlacementRationale::DeviceMemoryPreference {
                device_bytes: 0,
                ..
            })
        ));
        assert!(policy.replacement(&device, &host).is_none());
        let unknown = PreferenceRank { time: None, ..host };
        assert!(policy.replacement(&unknown, &device).is_none());
        assert!(policy.replacement(&device, &unknown).is_none());
        let fast = PreferenceRank {
            time: Some(Duration::from_micros(50)),
            ..device
        };
        assert!(policy.selection(&fast, &host).by_cost);
    }

    #[test]
    fn a_price_tiebreak_after_a_kv_switch_keeps_the_original_policy_reason() {
        let policy = preferences(KvPlacementPreference::DeviceStatic);
        let host = PreferenceRank {
            misplaced_attention: 1,
            time: None,
            ..Default::default()
        };
        let first_device = PreferenceRank {
            time: Some(Duration::from_micros(120)),
            ..Default::default()
        };
        let faster_device = PreferenceRank {
            time: Some(Duration::from_micros(80)),
            ..Default::default()
        };
        assert!(policy.replacement(&first_device, &host).is_some());
        assert!(policy.selection(&faster_device, &first_device).by_cost);
        let selected = policy.selection(&faster_device, &host);
        assert!(!selected.by_cost);
        assert!(matches!(
            selected.preference,
            Some(PlacementRationale::KvPlacementPolicy {
                preference: KvPlacementPreference::DeviceStatic
            })
        ));
    }
}
