//! Scheduling policy implementations.

use crate::Priority;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::time::Instant;

const CLASS_COUNT: usize = 3;

/// Deficit-weighted round-robin across priority classes.
///
/// Only backlogged classes accrue credit. A class that becomes idle has its
/// credit reset, so it cannot hoard service and return with an unbounded burst.
/// Weights must be non-zero to preserve the anti-starvation guarantee.
#[derive(Debug, Clone)]
pub struct FairSharePolicy {
    weights: [u32; CLASS_COUNT],
    deficits: [i128; CLASS_COUNT],
    tie_cursor: usize,
}

impl Default for FairSharePolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl FairSharePolicy {
    /// Create an equal-share policy.
    pub fn new() -> Self {
        Self::with_weights(1, 1, 1)
    }

    /// Create a policy with weights for `(Low, Normal, High)`.
    ///
    /// # Panics
    ///
    /// Panics if any weight is zero, because a zero-weight class could starve.
    pub fn with_weights(low: u32, normal: u32, high: u32) -> Self {
        assert!(
            low > 0 && normal > 0 && high > 0,
            "fair-share weights must be non-zero"
        );
        Self {
            weights: [low, normal, high],
            deficits: [0; CLASS_COUNT],
            tie_cursor: 0,
        }
    }

    /// Change one class's weight without carrying credit from the old weights.
    ///
    /// # Panics
    ///
    /// Panics if `weight` is zero.
    pub fn set_weight(&mut self, priority: Priority, weight: u32) {
        assert!(weight > 0, "fair-share weights must be non-zero");
        let index = class_index(priority);
        self.weights[index] = weight;
        self.deficits = [0; CLASS_COUNT];
    }

    /// Select the next class from the currently backlogged classes.
    pub fn select<I>(&mut self, active_priorities: I) -> Option<Priority>
    where
        I: IntoIterator<Item = Priority>,
    {
        let mut active = [false; CLASS_COUNT];
        for priority in active_priorities {
            active[class_index(priority)] = true;
        }

        if !active.iter().any(|is_active| *is_active) {
            self.deficits = [0; CLASS_COUNT];
            return None;
        }

        let mut total_weight = 0_i128;
        for (index, is_active) in active.iter().copied().enumerate() {
            if is_active {
                let weight = i128::from(self.weights[index]);
                self.deficits[index] = self.deficits[index].saturating_add(weight);
                total_weight = total_weight.saturating_add(weight);
            } else {
                // Idle classes neither accumulate nor retain burst credit.
                self.deficits[index] = 0;
            }
        }

        let mut selected = None;
        for offset in 0..CLASS_COUNT {
            let index = (self.tie_cursor + offset) % CLASS_COUNT;
            if !active[index] {
                continue;
            }
            selected = match selected {
                Some(current) if self.deficits[current] >= self.deficits[index] => Some(current),
                _ => Some(index),
            };
        }

        let selected = selected.expect("at least one class is active");
        self.deficits[selected] = self.deficits[selected].saturating_sub(total_weight);
        self.tie_cursor = (selected + 1) % CLASS_COUNT;
        Some(priority_from_index(selected))
    }
}

fn class_index(priority: Priority) -> usize {
    priority as usize
}

fn priority_from_index(index: usize) -> Priority {
    match index {
        0 => Priority::Low,
        1 => Priority::Normal,
        2 => Priority::High,
        _ => unreachable!("priority class index is bounded"),
    }
}

// TODO: Implement preemption policies (recompute vs swap)

/// Controls selection of waiting work. An admission deadline is exclusive
/// and ends at selection. Running work has its own cancellation protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionOptions {
    pub priority: Priority,
    pub start_before: Option<Instant>,
}

impl Default for AdmissionOptions {
    fn default() -> Self {
        Self {
            priority: Priority::Normal,
            start_before: None,
        }
    }
}

#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("request expired before admission; extend the start deadline or reduce the backlog")]
pub struct AdmissionExpired;

/// Give the oldest waiter at least every other selection. The other
/// selection prefers higher priority, then earlier deadlines, then FIFO.
/// Ordinary FIFO needs neither a clock read nor a queue scan.
pub struct AdmissionQueue<T> {
    waiting: VecDeque<(AdmissionOptions, T)>,
    scheduled: usize,
    oldest_next: bool,
    check_at: Option<Instant>,
}

impl<T> Default for AdmissionQueue<T> {
    fn default() -> Self {
        Self {
            waiting: VecDeque::new(),
            scheduled: 0,
            oldest_next: false,
            check_at: None,
        }
    }
}

impl<T> AdmissionQueue<T> {
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &T> {
        self.waiting.iter().map(|(_, item)| item)
    }

    pub fn push(&mut self, options: AdmissionOptions, item: T) {
        if let Some(deadline) = options.start_before {
            self.check_at = Some(self.check_at.map_or(deadline, |old| old.min(deadline)));
        }
        self.scheduled += usize::from(options != AdmissionOptions::default());
        self.waiting.push_back((options, item));
    }

    pub fn cancel(&mut self, matches: impl FnMut(&T) -> bool) -> bool {
        let Some(index) = self.iter().position(matches) else {
            return false;
        };
        self.remove(index);
        true
    }

    fn remove(&mut self, index: usize) -> T {
        let (options, item) = self.waiting.remove(index).expect("selected waiting item");
        self.scheduled -= usize::from(options != AdmissionOptions::default());
        if index == 0 {
            self.oldest_next = false;
        }
        // A stale lower bound can only cause one early expiry scan.
        if self.scheduled == 0 {
            self.check_at = None;
        }
        item
    }

    /// Reject expired waiters even when all slots are occupied. Call once
    /// per admission decision so a slow assignment cannot hide a timeout.
    pub fn poll(
        &mut self,
        available: bool,
        clock: impl FnOnce() -> Instant,
        mut expired: impl FnMut(&T),
    ) -> Option<T> {
        if let Some(check_at) = self.check_at {
            let now = clock();
            if now >= check_at {
                self.check_at = None;
                self.waiting.retain(|(options, item)| {
                    let Some(deadline) = options.start_before else {
                        return true;
                    };
                    if deadline <= now {
                        expired(item);
                        self.scheduled -= 1;
                        return false;
                    }
                    self.check_at = Some(self.check_at.map_or(deadline, |old| old.min(deadline)));
                    true
                });
                if self.waiting.is_empty() {
                    self.oldest_next = false;
                }
            }
        }
        if !available || self.waiting.is_empty() {
            return None;
        }
        let index = if self.scheduled == 0 || self.oldest_next {
            0
        } else {
            self.waiting
                .iter()
                .enumerate()
                .min_by_key(|(_, (options, _))| {
                    (
                        Reverse(options.priority),
                        options.start_before.is_none(),
                        options.start_before,
                    )
                })?
                .0
        };
        self.oldest_next = index != 0;
        Some(self.remove(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn dispatch_counts(
        policy: &mut FairSharePolicy,
        active: &[Priority],
        steps: usize,
    ) -> [usize; CLASS_COUNT] {
        let mut counts = [0; CLASS_COUNT];
        for _ in 0..steps {
            let selected = policy.select(active.iter().copied()).unwrap();
            counts[class_index(selected)] += 1;
        }
        counts
    }

    #[test]
    fn equal_weights_split_saturating_demand_evenly() {
        let mut policy = FairSharePolicy::new();
        let counts = dispatch_counts(&mut policy, &[Priority::Low, Priority::High], 1_000);

        assert_eq!(counts[class_index(Priority::Low)], 500);
        assert_eq!(counts[class_index(Priority::High)], 500);
    }

    #[test]
    fn three_to_one_weights_split_saturating_demand_proportionally() {
        let mut policy = FairSharePolicy::with_weights(1, 1, 3);
        let counts = dispatch_counts(&mut policy, &[Priority::Low, Priority::High], 400);

        assert_eq!(counts[class_index(Priority::Low)], 100);
        assert_eq!(counts[class_index(Priority::High)], 300);
    }

    #[test]
    fn low_weight_class_has_a_bounded_wait() {
        let mut policy = FairSharePolicy::with_weights(1, 1, 3);
        let mut high_streak = 0;

        for _ in 0..400 {
            match policy.select([Priority::Low, Priority::High]).unwrap() {
                Priority::Low => high_streak = 0,
                Priority::High => {
                    high_streak += 1;
                    assert!(
                        high_streak <= 3,
                        "weight-1 class waited beyond the 3:1 service bound"
                    );
                }
                Priority::Normal => unreachable!(),
            }
        }
    }

    #[test]
    fn idle_class_cannot_hoard_credit_for_a_return_burst() {
        let mut policy = FairSharePolicy::with_weights(1, 1, 3);

        dispatch_counts(&mut policy, &[Priority::Low, Priority::High], 40);
        for _ in 0..10_000 {
            assert_eq!(policy.select([Priority::High]), Some(Priority::High));
        }

        let counts = dispatch_counts(&mut policy, &[Priority::Low, Priority::High], 40);
        assert_eq!(counts[class_index(Priority::Low)], 10);
        assert_eq!(counts[class_index(Priority::High)], 30);
    }

    #[test]
    fn reweighting_resets_all_classes_to_a_fair_baseline() {
        let mut policy = FairSharePolicy::with_weights(1, 1, 10);

        dispatch_counts(&mut policy, &[Priority::Low, Priority::High], 104);
        policy.set_weight(Priority::High, 1);

        let mut previous = None;
        let mut counts = [0; CLASS_COUNT];
        for _ in 0..20 {
            let selected = policy.select([Priority::Low, Priority::High]).unwrap();
            assert_ne!(
                previous,
                Some(selected),
                "reweighting should not leave either class with stale burst credit"
            );
            counts[class_index(selected)] += 1;
            previous = Some(selected);
        }

        assert_eq!(counts[class_index(Priority::Low)], 10);
        assert_eq!(counts[class_index(Priority::High)], 10);
    }

    #[test]
    fn maximum_weights_do_not_overflow_deficit_updates() {
        let mut policy = FairSharePolicy::with_weights(u32::MAX, u32::MAX, u32::MAX);
        let counts = dispatch_counts(
            &mut policy,
            &[Priority::Low, Priority::Normal, Priority::High],
            3_000,
        );

        assert_eq!(counts, [1_000, 1_000, 1_000]);
    }

    #[test]
    fn admission_bounds_bypass_under_continuous_priority_arrivals() {
        let mut queue = AdmissionQueue::default();
        let no_clock = || panic!("untimed work read the clock");
        for i in 0..32 {
            queue.push(
                AdmissionOptions {
                    priority: Priority::Low,
                    start_before: None,
                },
                i,
            );
        }
        for i in 0..32 {
            queue.push(
                AdmissionOptions {
                    priority: Priority::High,
                    start_before: None,
                },
                100 + i,
            );
            assert_eq!(queue.poll(true, no_clock, |_| panic!()), Some(100 + i));
            queue.push(AdmissionOptions::default(), 200 + i);
            assert_eq!(queue.poll(true, no_clock, |_| panic!()), Some(i));
        }
        for i in 0..32 {
            assert_eq!(queue.poll(true, no_clock, |_| panic!()), Some(200 + i));
        }
    }

    #[test]
    fn admission_deadlines_order_ties_and_expire_without_capacity() {
        let mut queue = AdmissionQueue::default();
        let now = Instant::now();
        let at = |secs| AdmissionOptions {
            priority: Priority::Normal,
            start_before: Some(now + Duration::from_secs(secs)),
        };
        queue.push(AdmissionOptions::default(), 0);
        queue.push(at(4), 1);
        queue.push(at(3), 2);
        queue.push(at(3), 3);
        queue.push(at(1), 4);
        queue.push(at(2), 5);
        assert!(queue.cancel(|&n| n == 4));
        let mut expired = Vec::new();
        for sec in 1..=2 {
            assert_eq!(
                queue.poll(
                    false,
                    || now + Duration::from_secs(sec),
                    |&id| expired.push(id)
                ),
                None
            );
        }
        assert_eq!(expired, [5]);
        for id in [2, 0, 3, 1] {
            assert_eq!(
                queue.poll(true, || now + Duration::from_secs(2), |_| panic!()),
                Some(id)
            );
        }
    }
}
