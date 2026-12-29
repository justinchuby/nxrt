//! Assign shared capacity across independently executable regions.
//! Each option describes the expected traffic over the same planning horizon.
//! The caller supplies positive savings relative to the already available
//! fallback, charging each retained allocation once across both phases.
use std::num::{NonZeroU64, NonZeroUsize};

/// Compare mutually exclusive placements over one forecast. Headroom is
/// additional Host space while the current placement and its pins are live.
#[derive(Clone, Copy, Debug)]
pub struct SwitchBudget {
    pub turns: std::num::NonZeroU32,
    pub current_turn_ns: NonZeroU64,
    /// Stay put on ties and when the net saving only reaches this margin.
    pub min_savings_ns: u64,
    pub host_headroom: u64,
}

/// Caller estimates for the same workload and concurrency as the incumbent.
#[derive(Clone, Copy, Debug)]
pub struct SwitchEstimate {
    pub turn_ns: NonZeroU64,
    /// One-time costs other than the logical payload transfer.
    pub setup_ns: u64,
    /// Effective end-to-end throughput, including any packing.
    pub copy_bytes_per_second: NonZeroU64,
    /// Additional Host headroom for execution, private writes and overhead.
    /// Exclude receiving storage, staging and any writes priced by the runtime.
    pub execution_host_bytes: u64,
}

/// Host footprint supplied by the owners of a candidate placement.
#[derive(Clone, Copy, Debug, Default)]
pub struct SwitchStorage {
    pub copy_bytes: u64,
    pub retained_bytes: u64,
    pub staging_bytes: u64,
    /// Additional backing for forecast writes while the cut stays pinned.
    pub write_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwitchQuote {
    /// Logical bytes moved, used only to price conversion time.
    pub copy_bytes: u64,
    /// Receiving storage, including capacity and padding.
    pub retained_bytes: u64,
    /// Peak transfer scratch, including store-private workspace.
    pub staging_bytes: u64,
    /// Additional private backing. Already includes split destinations.
    pub write_bytes: u64,
    pub peak_host_bytes: u128,
    pub conversion_ns: u128,
    /// Signed saving over all turns after paying setup and conversion once.
    pub savings_ns: i128,
    pub eligible: bool,
}

impl SwitchBudget {
    /// Price a proven transfer without reserving memory. Callers must still
    /// admit actual allocations before replacing the incumbent.
    pub fn quote(self, estimate: SwitchEstimate, storage: SwitchStorage) -> SwitchQuote {
        let SwitchStorage {
            copy_bytes,
            retained_bytes,
            staging_bytes,
            write_bytes,
        } = storage;
        let peak_host_bytes = u128::from(retained_bytes)
            + u128::from(write_bytes)
            + u128::from(staging_bytes)
            + u128::from(estimate.execution_host_bytes);
        // A u64 payload scaled by 1e9 and u64 timings scaled by a u32
        // horizon both fit in i128. Round transfer time against switching.
        let conversion_ns = (u128::from(copy_bytes) * 1_000_000_000)
            .div_ceil(u128::from(estimate.copy_bytes_per_second.get()));
        let savings_ns = (i128::from(self.current_turn_ns.get())
            - i128::from(estimate.turn_ns.get()))
            * i128::from(self.turns.get())
            - i128::from(estimate.setup_ns)
            - conversion_ns as i128;
        SwitchQuote {
            copy_bytes,
            retained_bytes,
            staging_bytes,
            write_bytes,
            peak_host_bytes,
            conversion_ns,
            savings_ns,
            eligible: peak_host_bytes <= u128::from(self.host_headroom)
                && savings_ns > i128::from(self.min_savings_ns),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ResidencyBudget {
    pub bytes: u64,
    /// Independent allocations available across all owners and phases.
    pub max_regions: Option<NonZeroUsize>,
}

#[derive(Debug, Clone, Copy)]
pub struct ResidencyOffer {
    pub bytes: NonZeroU64,
    pub prefill_savings_ns: u64,
    pub decode_savings_ns: u64,
    pub setup_ns: u64,
}

impl ResidencyOffer {
    pub(crate) fn benefit(self) -> u64 {
        self.prefill_savings_ns
            .saturating_add(self.decode_savings_ns)
            .saturating_sub(self.setup_ns)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct ResidencyPlan {
    /// Indices into the original offers, in admission order.
    pub selected: Vec<usize>,
    pub bytes: u64,
    pub savings_ns: u128,
}

/// Suggest a smaller slot budget for a fresh admission pass. Aim for half
/// the funded count, preferring a boundary between distinct net savings.
/// A byte constraint can change the winners on the next pass.
pub fn smaller_region_limit(
    funded: impl IntoIterator<Item = ResidencyOffer>,
) -> Option<NonZeroUsize> {
    let mut gains: Vec<_> = funded.into_iter().map(ResidencyOffer::benefit).collect();
    gains.sort_unstable_by(|a, b| b.cmp(a));
    let half = gains.len() / 2;
    let count = (1..gains.len())
        .filter(|&i| gains[i - 1] != gains[i])
        .min_by_key(|&i| i.abs_diff(half))
        .unwrap_or(half);
    NonZeroUsize::new(count)
}

/// For bytes alone, compare benefit per byte against the best standalone
/// offer (at least half the optimum for additive savings). When region count
/// also constrains admission, compare greedy plans priced by bytes, by slots,
/// and by the larger fraction of either resource. These are heuristics.
/// Stable ties preserve caller priority within each ranking.
pub fn plan_residency(offers: &[ResidencyOffer], budget: ResidencyBudget) -> ResidencyPlan {
    let mut order: Vec<_> = offers
        .iter()
        .enumerate()
        .filter(|(_, o)| o.bytes.get() <= budget.bytes && o.benefit() > 0)
        .map(|(i, _)| i)
        .collect();
    let limit = budget.max_regions.map_or(usize::MAX, NonZeroUsize::get);
    let pack = |indices: &[usize]| {
        let mut plan = ResidencyPlan {
            selected: Vec::new(),
            bytes: 0,
            savings_ns: 0,
        };
        for &i in indices {
            let offer = offers[i];
            if offer.bytes.get() <= budget.bytes - plan.bytes {
                plan.bytes += offer.bytes.get();
                plan.savings_ns += u128::from(offer.benefit());
                plan.selected.push(i);
                if plan.selected.len() == limit {
                    break;
                }
            }
        }
        plan
    };
    let density = |i: usize, j: usize, floor: u64| {
        let (a, b) = (offers[i], offers[j]);
        let lhs = u128::from(a.benefit()) * u128::from(b.bytes.get().max(floor));
        let rhs = u128::from(b.benefit()) * u128::from(a.bytes.get().max(floor));
        rhs.cmp(&lhs).then(i.cmp(&j))
    };
    order.sort_unstable_by(|&i, &j| density(i, j, 0));
    let mut plan = pack(&order);
    if limit < order.len() {
        // Each slot consumes at least 1 / limit of the available slots.
        for floor in [budget.bytes.div_ceil(limit as u64), budget.bytes] {
            order.sort_unstable_by(|&i, &j| density(i, j, floor));
            let candidate = pack(&order);
            if candidate.savings_ns > plan.savings_ns {
                plan = candidate;
            }
        }
    } else if let Some(&i) = order
        .iter()
        .min_by_key(|&&i| std::cmp::Reverse(offers[i].benefit()))
        && u128::from(offers[i].benefit()) > plan.savings_ns
    {
        return pack(&[i]);
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_requires_net_savings_and_peak_headroom() {
        let budget = SwitchBudget {
            turns: 4.try_into().unwrap(),
            current_turn_ns: 10.try_into().unwrap(),
            min_savings_ns: 5,
            host_headroom: 12,
        };
        let mut offer = SwitchEstimate {
            turn_ns: 7.try_into().unwrap(),
            setup_ns: 4,
            copy_bytes_per_second: 2_000_000_000.try_into().unwrap(),
            execution_host_bytes: 5,
        };
        let cost = SwitchStorage {
            copy_bytes: 5,
            retained_bytes: 5,
            staging_bytes: 2,
            write_bytes: 0,
        };
        let tie = budget.quote(offer, cost);
        assert_eq!((tie.conversion_ns, tie.savings_ns), (3, 5));
        assert!(!tie.eligible);
        offer.setup_ns -= 1;
        assert!(budget.quote(offer, cost).eligible);
        assert!(
            !budget
                .quote(
                    offer,
                    SwitchStorage {
                        staging_bytes: 3,
                        ..cost
                    }
                )
                .eligible
        );
        let writing = budget.quote(
            offer,
            SwitchStorage {
                write_bytes: 1,
                ..cost
            },
        );
        assert_eq!(writing.peak_host_bytes, 13);
        assert!(!writing.eligible);
        let padded = budget.quote(
            offer,
            SwitchStorage {
                retained_bytes: 6,
                ..cost
            },
        );
        assert_eq!(padded.peak_host_bytes, 13);
        assert_eq!(padded.conversion_ns, tie.conversion_ns);
        assert!(!padded.eligible);
        offer.copy_bytes_per_second = NonZeroU64::MIN;
        offer.execution_host_bytes = u64::MAX;
        let huge = budget.quote(
            offer,
            SwitchStorage {
                copy_bytes: u64::MAX,
                retained_bytes: u64::MAX,
                staging_bytes: u64::MAX,
                write_bytes: u64::MAX,
            },
        );
        assert_eq!(huge.peak_host_bytes, 4 * u128::from(u64::MAX));
        assert!(huge.savings_ns < 0 && !huge.eligible);
    }
    fn bytes(bytes: u64) -> ResidencyBudget {
        ResidencyBudget {
            bytes,
            max_regions: None,
        }
    }
    fn offer(bytes: u64, prefill: u64, decode: u64, setup: u64) -> ResidencyOffer {
        ResidencyOffer {
            bytes: NonZeroU64::new(bytes).unwrap(),
            prefill_savings_ns: prefill,
            decode_savings_ns: decode,
            setup_ns: setup,
        }
    }
    #[test]
    fn smaller_budgets_use_funded_net_savings() {
        let a = offer(1, 10, 2, 3);
        let b = offer(2, 9, 0, 0);
        let c = offer(1, 4, 0, 0);
        assert_eq!(smaller_region_limit([]), None);
        assert_eq!(smaller_region_limit([a]), None);
        assert_eq!(smaller_region_limit([a; 5]), NonZeroUsize::new(2));
        assert_eq!(smaller_region_limit([c, a, b, c, a]), NonZeroUsize::new(3));
        assert_eq!(
            smaller_region_limit([c, a, b, c, a, offer(1, 1, 0, 0), c, c]),
            NonZeroUsize::new(3)
        );
    }

    #[test]
    fn phases_share_one_allocation_and_setup_can_preclude_offload() {
        let options = [
            offer(5, 90, 0, 10),
            offer(5, 50, 60, 20),
            offer(2, 3, 0, 4),
            offer(7, 400, 400, 1),
        ];
        assert_eq!(
            plan_residency(&options, bytes(6)),
            ResidencyPlan {
                selected: vec![1],
                bytes: 5,
                savings_ns: 90
            }
        );
        assert!(plan_residency(&options, bytes(0)).selected.is_empty());
    }
    #[test]
    fn joint_limits_favor_two_medium_regions_over_tiny_or_indivisible_choices() {
        let options = [
            offer(1, 8, 0, 0),
            offer(10, 65, 0, 0),
            offer(5, 35, 0, 0),
            offer(5, 15, 25, 5),
            offer(5, 100, 0, 100),
        ];
        let budget = ResidencyBudget {
            bytes: 10,
            max_regions: NonZeroUsize::new(2),
        };
        assert_eq!(
            plan_residency(&options, budget),
            ResidencyPlan {
                selected: vec![2, 3],
                bytes: 10,
                savings_ns: 70
            }
        );
        assert_eq!(
            plan_residency(
                &options,
                ResidencyBudget {
                    max_regions: Some(NonZeroUsize::MIN),
                    ..budget
                }
            )
            .selected,
            vec![1]
        );
    }

    #[test]
    fn scarce_slots_rank_total_savings_without_overflow() {
        let options = [
            offer(1, 1, 0, 0),
            offer(u64::MAX - 1, u64::MAX, 0, 0),
            offer(1, u64::MAX, 0, 0),
            offer(1, u64::MAX, 0, 0),
        ];
        let budget = ResidencyBudget {
            bytes: u64::MAX,
            max_regions: NonZeroUsize::new(2),
        };
        let plan = plan_residency(&options, budget);
        assert_eq!(plan.selected, vec![2, 3]);
        assert_eq!(plan.savings_ns, 2 * u128::from(u64::MAX));
    }

    #[test]
    fn compare_indivisible_regions_and_break_ties_in_request_order() {
        assert_eq!(
            plan_residency(&[offer(1, 2, 0, 0), offer(100, 190, 0, 0)], bytes(100)).selected,
            vec![1]
        );
        assert_eq!(
            plan_residency(&[offer(10, 20, 0, 0); 3], bytes(20)).selected,
            vec![0, 1]
        );
        assert_eq!(
            plan_residency(&[offer(u64::MAX, u64::MAX, 0, 0); 2], bytes(u64::MAX)).selected,
            vec![0]
        );
    }
}
