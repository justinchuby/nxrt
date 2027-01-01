use super::*;

/// Identity is derived from the canonical expert key, with expert zero as the
/// bank representative; the cardinality completes its capacity bound.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ExpertBankKey {
    pub(super) representative: ExpertCacheKey,
    pub(super) experts: usize,
}

pub(super) struct ExpertBank {
    pub(super) key: ExpertBankKey,
    pub(super) expanded_bytes: usize,
}

pub(super) type ExpertBanks = BTreeMap<ExpertBankKey, Weak<ExpertBank>>;

pub(super) struct HostCacheEntry {
    // Retained payloads keep their bank in the shared capacity proof even after
    // the operation (or compiled kernel) that created them has finished.
    pub(super) _bank: Arc<ExpertBank>,
    pub(super) weights: Arc<DequantizedExpert>,
    pub(super) expanded_bytes: usize,
    pub(super) frequency: u64,
    pub(super) last_used: u64,
    pub(super) pin_until: u64,
}

#[derive(Default)]
pub(super) struct AdmissionHistory {
    pub(super) frequency: u64,
    pub(super) last_used: u64,
}

#[derive(Default)]
pub(super) struct HostExpertCache {
    pub(super) entries: BTreeMap<ExpertCacheKey, HostCacheEntry>,
    pub(super) history: BTreeMap<ExpertCacheKey, AdmissionHistory>,
    pub(super) owned_bytes: usize,
    pub(super) reported_owned_bytes: u64,
    pub(super) reported_budget_bytes: u64,
    pub(super) clock: u64,
}

pub(super) const ADMISSION_FREQUENCY: u64 = 2;

pub(super) const PIN_FREQUENCY: u64 = 3;

pub(super) const PIN_WINDOW: u64 = 8;

pub(super) const HISTORY_DECAY_WINDOW: u64 = 64;

pub(super) const HISTORY_EXPIRY_WINDOW: u64 = HISTORY_DECAY_WINDOW * 256;

pub(super) const MAX_ADMISSION_HISTORY_ENTRIES: usize = 4096;

pub(super) struct HostCacheFill {
    pub(super) key: ExpertCacheKey,
    pub(super) bank: Arc<ExpertBank>,
    pub(super) expanded_bytes: usize,
    pub(super) frequency: u64,
    pub(super) last_used: u64,
}

pub(super) enum HostCachePlan {
    Ready(ExpertLease),
    Fill(HostCacheFill),
}

impl HostExpertCache {
    pub(super) fn hit(
        &mut self,
        key: &ExpertCacheKey,
        budget_bytes: usize,
    ) -> Result<Option<Arc<DequantizedExpert>>> {
        let Some(entry) = self.entries.get_mut(key) else {
            return Ok(None);
        };
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or_else(|| error("host-cache access clock overflow"))?;
        let now = self.clock;
        entry.frequency = entry.frequency.saturating_add(1);
        entry.last_used = now;
        if entry.frequency >= PIN_FREQUENCY {
            entry.pin_until = now.saturating_add(PIN_WINDOW);
        }
        let weights = Arc::clone(&entry.weights);
        metrics().record_host_cache_hit();
        self.record_residency(budget_bytes)?;
        Ok(Some(weights))
    }

    /// Select policy under the payload lock; allocation and retired-payload
    /// destruction happen only after the caller has released that lock.
    pub(super) fn plan_lease(
        &mut self,
        key: ExpertCacheKey,
        expanded_bytes: usize,
        budget_bytes: usize,
        bank: Arc<ExpertBank>,
    ) -> (Result<HostCachePlan>, Vec<HostCacheEntry>) {
        let mut retired = Vec::new();
        let result = (|| -> Result<HostCachePlan> {
            if let Some(weights) = self.hit(&key, budget_bytes)? {
                return Ok(HostCachePlan::Ready(ExpertLease::Hit(weights)));
            }
            self.clock = self
                .clock
                .checked_add(1)
                .ok_or_else(|| error("host-cache access clock overflow"))?;
            let now = self.clock;
            metrics().record_host_cache_miss();
            if budget_bytes == 0 || expanded_bytes == 0 || expanded_bytes > budget_bytes {
                self.record_residency(budget_bytes)?;
                return Ok(HostCachePlan::Ready(ExpertLease::Transient));
            }
            self.prune_history(now);
            let history = self.history.entry(key.clone()).or_default();
            if now.saturating_sub(history.last_used) > HISTORY_DECAY_WINDOW {
                history.frequency /= 2;
            }
            history.frequency = history.frequency.saturating_add(1);
            history.last_used = now;
            let candidate_frequency = history.frequency;
            if candidate_frequency < ADMISSION_FREQUENCY {
                self.record_residency(budget_bytes)?;
                return Ok(HostCachePlan::Ready(ExpertLease::Transient));
            }
            let required = self
                .owned_bytes
                .checked_add(expanded_bytes)
                .ok_or_else(|| error("owned host-cache byte count overflow"))?;
            let mut victims = Vec::new();
            if required > budget_bytes {
                let mut candidates = self
                    .entries
                    .iter()
                    .filter(|(_, entry)| {
                        Arc::strong_count(&entry.weights) == 1
                            && entry.pin_until < now
                            && candidate_frequency > entry.frequency
                    })
                    .map(|(key, entry)| {
                        (
                            entry.frequency,
                            entry.last_used,
                            key.clone(),
                            entry.expanded_bytes,
                        )
                    })
                    .collect::<Vec<_>>();
                candidates.sort_by_key(|(frequency, last_used, _, _)| (*frequency, *last_used));
                let mut reclaim = required - budget_bytes;
                for (_, _, victim, bytes) in candidates {
                    victims.push(victim);
                    reclaim = reclaim.saturating_sub(bytes);
                    if reclaim == 0 {
                        break;
                    }
                }
                if reclaim != 0 {
                    self.record_residency(budget_bytes)?;
                    return Ok(HostCachePlan::Ready(ExpertLease::Transient));
                }
            }
            for victim in &victims {
                if let Some(entry) = self.entries.remove(victim) {
                    let bytes = entry.expanded_bytes;
                    retired.push(entry);
                    self.owned_bytes = self.owned_bytes.checked_sub(bytes).ok_or_else(|| error(format!(
                        "host expert cache layer {} expert {} accounting underflow: cannot retire {bytes} bytes from {} owned bytes; recreate the CPU provider and report inconsistent cache accounting",
                        victim.layer_id, victim.expert, self.owned_bytes,
                    )))?;
                }
            }
            metrics()
                .record_host_cache_evictions(victims.len())
                .map_err(error)?;
            self.record_residency(budget_bytes)?;
            Ok(HostCachePlan::Fill(HostCacheFill {
                key,
                bank,
                expanded_bytes,
                frequency: candidate_frequency,
                last_used: now,
            }))
        })();
        (result, retired)
    }

    pub(super) fn publish(
        &mut self,
        fill: HostCacheFill,
        weights: Arc<DequantizedExpert>,
        budget_bytes: usize,
    ) -> Result<ExpertLease> {
        let total = self
            .owned_bytes
            .checked_add(fill.expanded_bytes)
            .ok_or_else(|| error("owned host-cache byte count overflow"))?;
        if total > budget_bytes || self.entries.contains_key(&fill.key) {
            return Err(error(
                "host-cache fill publication lost its exclusive cold-fill policy slot; preserve the fill gate through allocation and publication",
            ));
        }
        self.history.remove(&fill.key);
        self.entries.insert(
            fill.key,
            HostCacheEntry {
                _bank: fill.bank,
                weights: Arc::clone(&weights),
                expanded_bytes: fill.expanded_bytes,
                frequency: fill.frequency,
                last_used: fill.last_used,
                pin_until: 0,
            },
        );
        self.owned_bytes = total;
        self.record_residency(budget_bytes)?;
        Ok(ExpertLease::Filled(weights))
    }

    #[cfg(test)]
    pub(super) fn lease_registered<F>(
        &mut self,
        key: ExpertCacheKey,
        expanded_bytes: usize,
        budget_bytes: usize,
        load: F,
        bank: Arc<ExpertBank>,
    ) -> Result<ExpertLease>
    where
        F: FnOnce() -> Result<DequantizedExpert>,
    {
        let trimmed = self.trim_to_budget(budget_bytes)?;
        drop(trimmed);
        let (plan, retired) = self.plan_lease(key, expanded_bytes, budget_bytes, bank);
        drop(retired);
        match plan? {
            HostCachePlan::Ready(lease) => Ok(lease),
            HostCachePlan::Fill(fill) => self.publish(fill, Arc::new(load()?), budget_bytes),
        }
    }

    #[cfg(test)]
    pub(super) fn lease<F>(
        &mut self,
        key: ExpertCacheKey,
        expanded_bytes: usize,
        budget_bytes: usize,
        load: F,
    ) -> Result<ExpertLease>
    where
        F: FnOnce() -> Result<DequantizedExpert>,
    {
        let mut representative = key.clone();
        representative.expert = 0;
        let bank = Arc::new(ExpertBank {
            key: ExpertBankKey {
                representative,
                experts: usize::MAX,
            },
            expanded_bytes,
        });
        self.lease_registered(key, expanded_bytes, budget_bytes, load, bank)
    }

    pub(super) fn prune_history(&mut self, now: u64) {
        self.history
            .retain(|_, history| now.saturating_sub(history.last_used) <= HISTORY_EXPIRY_WINDOW);
        while self.history.len() >= MAX_ADMISSION_HISTORY_ENTRIES {
            let Some(victim) = self
                .history
                .iter()
                .min_by_key(|(_, history)| (history.frequency, history.last_used))
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            self.history.remove(&victim);
        }
    }

    #[cfg(test)]
    pub(super) fn trim_to_budget(&mut self, budget_bytes: usize) -> Result<Vec<HostCacheEntry>> {
        if self.owned_bytes <= budget_bytes {
            self.record_residency(budget_bytes)?;
            return Ok(Vec::new());
        }
        let mut candidates = self
            .entries
            .iter()
            .filter(|(_, entry)| Arc::strong_count(&entry.weights) == 1)
            .map(|(key, entry)| {
                (
                    entry.last_used,
                    entry.frequency,
                    key.clone(),
                    entry.expanded_bytes,
                )
            })
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(last_used, frequency, _, _)| (*last_used, *frequency));
        let mut victims = Vec::new();
        let mut projected = self.owned_bytes;
        for (_, _, key, bytes) in candidates {
            victims.push(key);
            projected = projected
                .checked_sub(bytes)
                .ok_or_else(|| error("host-cache trim byte accounting underflow"))?;
            if projected <= budget_bytes {
                break;
            }
        }
        if projected > budget_bytes {
            return Err(error(format!(
                "cannot lower owned host-cache budget to {budget_bytes} bytes while {projected} bytes are leased"
            )));
        }
        let retired = victims
            .iter()
            .filter_map(|victim| self.entries.remove(victim))
            .collect();
        self.owned_bytes = projected;
        metrics()
            .record_host_cache_evictions(victims.len())
            .map_err(error)?;
        self.record_residency(budget_bytes)?;
        Ok(retired)
    }

    pub(super) fn record_residency(&mut self, budget_bytes: usize) -> Result<()> {
        let (owned, budget) = metrics()
            .record_host_cache_residency(
                self.reported_owned_bytes,
                self.owned_bytes,
                self.reported_budget_bytes,
                budget_bytes,
            )
            .map_err(error)?;
        self.reported_owned_bytes = owned;
        self.reported_budget_bytes = budget;
        Ok(())
    }

    pub(super) fn release_residency(&mut self) {
        metrics()
            .release_host_cache_residency(self.reported_owned_bytes, self.reported_budget_bytes);
        self.reported_owned_bytes = 0;
        self.reported_budget_bytes = 0;
    }
}

impl Drop for HostExpertCache {
    fn drop(&mut self) {
        self.release_residency();
    }
}

pub(super) struct WeightOffloadHostCacheInner {
    pub(super) cache: Mutex<HostExpertCache>,
    pub(super) retention_bytes: u64,
    pub(super) memory: DerivedWeightMemory,
    pub(super) effective_retention: OnceLock<usize>,
    pub(super) banks: RwLock<ExpertBanks>,
    // Serialize cold publication, never holding the payload lock across a
    // governor callback, allocation, dequantization, or retired-payload drop.
    pub(super) fill: Mutex<()>,
}

impl crate::resources::IdleWeightCache for WeightOffloadHostCacheInner {
    fn reclaim_idle(&self, want: usize) -> Result<usize> {
        let mut retired = Vec::new();
        let result = {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (|| {
                let mut released = 0usize;
                // Frequency pins guide ordinary retention, not physical pressure.
                // Active Arc readers always remain protected.
                while released < want {
                    let candidate = cache
                        .entries
                        .iter()
                        .filter(|(_, entry)| Arc::strong_count(&entry.weights) == 1)
                        .min_by_key(|(_, entry)| (entry.frequency, entry.last_used))
                        .map(|(key, _)| key.clone());
                    let Some(key) = candidate else {
                        break;
                    };
                    let entry = cache
                        .entries
                        .remove(&key)
                        .expect("selected idle expert exists");
                    let bytes = entry.expanded_bytes;
                    retired.push(entry);
                    cache.owned_bytes = cache.owned_bytes.checked_sub(bytes)
                        .ok_or_else(|| error("idle expert reclamation exceeded owned cache bytes; recreate the CPU provider and report inconsistent cache accounting"))?;
                    released += bytes;
                }
                metrics()
                    .record_host_cache_evictions(retired.len())
                    .map_err(error)?;
                let budget = usize::try_from(cache.reported_budget_bytes)
                    .expect("reported cache budget originated from an addressable usize");
                cache.record_residency(budget)?;
                Ok(released)
            })()
        };
        drop(retired);
        result
    }
}

/// Shared expert retention policy and payloads funded by their own Host grants.
#[derive(Clone)]
pub(crate) struct WeightOffloadHostCache {
    pub(super) inner: Arc<WeightOffloadHostCacheInner>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum HostPrefetchEligibility {
    Streaming,
    FullyResident,
    InsufficientCapacity {
        required_bytes: u128,
        budget_bytes: usize,
    },
    CapacityOverflow,
}

impl HostPrefetchEligibility {
    pub(super) fn allows_pipeline(&self) -> bool {
        matches!(self, Self::Streaming | Self::FullyResident)
    }
}

pub(super) enum HostBankSnapshot<'a> {
    // A frozen zero budget cannot admit anything, so no registry lock is needed.
    Streaming,
    Registered(RwLockReadGuard<'a, ExpertBanks>),
}

/// Borrow the immutable retention decision and freeze bank membership through
/// the routed operation. Workers borrow this proof rather than taking another
/// reader behind a pending cold registrar.
pub(super) struct HostCacheOperation<'a> {
    pub(super) banks: HostBankSnapshot<'a>,
    pub(super) bank: Arc<ExpertBank>,
    pub(super) cache: &'a WeightOffloadHostCacheInner,
    pub(super) budget_bytes: usize,
}

impl<'cache> HostCacheOperation<'cache> {
    pub(super) fn serial_streaming_window<'operation>(
        &'operation self,
        groups: usize,
        fc1: &QuantizedExperts<'operation>,
        fc2: &QuantizedExperts<'operation>,
        fc3: Option<&QuantizedExperts<'operation>>,
    ) -> Option<SerialStreamingWindow<'operation, 'cache>> {
        (groups > 1
            && matches!(self.banks, HostBankSnapshot::Streaming)
            && self.cache.memory.is_governed())
        .then_some(SerialStreamingWindow {
            source: SerialExpertSource::Offload(self),
            fc1: *fc1,
            fc2: *fc2,
            fc3: fc3.copied(),
            payload: None,
        })
    }

    pub(super) fn prefetch_eligibility(&self) -> HostPrefetchEligibility {
        let HostBankSnapshot::Registered(banks) = &self.banks else {
            return HostPrefetchEligibility::Streaming;
        };
        let Some(required_bytes) =
            banks
                .values()
                .filter_map(Weak::upgrade)
                .try_fold(0u128, |sum, bank| {
                    sum.checked_add(
                        (bank.key.experts as u128).checked_mul(bank.expanded_bytes as u128)?,
                    )
                })
        else {
            return HostPrefetchEligibility::CapacityOverflow;
        };
        if required_bytes <= self.budget_bytes as u128 {
            HostPrefetchEligibility::FullyResident
        } else {
            HostPrefetchEligibility::InsufficientCapacity {
                required_bytes,
                budget_bytes: self.budget_bytes,
            }
        }
    }

    /// Prepare an eligible pipeline scope while this operation freezes bank
    /// membership. Reject capacity-ineligible operations before consuming the
    /// selected experts, locking payloads, pinning hits or requesting grants.
    pub(super) fn prefetch_memory(
        &self,
        experts: &ExpertGroupCounts<'_>,
    ) -> Result<Option<ExpertMemoryScope<'_>>> {
        if !self.prefetch_eligibility().allows_pipeline() {
            return Ok(None);
        }
        if !self.cache.memory.is_governed() {
            return Ok(Some(ExpertMemoryScope::OnDemand(&self.cache.memory)));
        }
        if self.budget_bytes == 0 {
            let Some(bytes) = self.bank.expanded_bytes.checked_mul(2) else {
                return Ok(None);
            };
            return match self.cache.memory.try_grant(bytes)? {
                WeightAdmission::Granted(grant) => {
                    Ok(Some(ExpertMemoryScope::StreamingWindow(Arc::new(grant))))
                }
                WeightAdmission::Declined(reason) => {
                    nxrt_ep_api::record_kernel_variant_stage!(
                        "prefetch",
                        "qmoe.serial",
                        "two streaming expert slots require {bytes} Host bytes: {reason}"
                    );
                    Ok(None)
                }
            };
        }
        let (pins, missing) = {
            let cache = self
                .cache
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut pins = Vec::new();
            let mut missing = Vec::new();
            let mut key = self.bank.key.representative.clone();
            for expert in experts.expert_ids() {
                key.expert = expert;
                if let Some(entry) = cache.entries.get(&key) {
                    pins.push(Arc::clone(&entry.weights));
                } else {
                    missing.push(expert);
                }
            }
            (pins, missing)
        };
        let mut grants = BTreeMap::new();
        if !missing.is_empty() {
            let Some(bytes) = self.bank.expanded_bytes.checked_mul(missing.len()) else {
                return Ok(None);
            };
            let mut group = match self.cache.memory.try_grant(bytes)? {
                WeightAdmission::Granted(grant) => grant,
                WeightAdmission::Declined(reason) => {
                    nxrt_ep_api::record_kernel_variant_stage!(
                        "prefetch",
                        "qmoe.serial",
                        "complete missing selected experts require {bytes} Host bytes: {reason}"
                    );
                    return Ok(None);
                }
            };
            for expert in missing {
                grants.insert(expert, group.split_off(self.bank.expanded_bytes)?);
            }
        }
        Ok(Some(ExpertMemoryScope::Selected {
            grants: Mutex::new(grants),
            _pins: pins,
        }))
    }

    #[cfg(test)]
    pub(super) fn registered_bank_count(&self) -> usize {
        match &self.banks {
            HostBankSnapshot::Streaming => 0,
            HostBankSnapshot::Registered(banks) => banks.len(),
        }
    }

    pub(super) fn lease<F>(
        &self,
        expert: usize,
        memory: &ExpertMemoryScope<'_>,
        load: F,
    ) -> Result<ExpertLease>
    where
        F: FnOnce(Option<Arc<DerivedWeightGrant>>) -> Result<DequantizedExpert>,
    {
        if self.budget_bytes == 0 {
            metrics().record_host_cache_miss();
            return Ok(ExpertLease::Transient);
        }
        let mut key = self.bank.key.representative.clone();
        key.expert = expert;
        if let Some(weights) = self
            .cache
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .hit(&key, self.budget_bytes)?
        {
            return Ok(ExpertLease::Hit(weights));
        }
        let _fill = self
            .cache
            .fill
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (plan, retired) = self
            .cache
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .plan_lease(
                key,
                self.bank.expanded_bytes,
                self.budget_bytes,
                Arc::clone(&self.bank),
            );
        drop(retired);
        match plan? {
            HostCachePlan::Ready(lease) => Ok(lease),
            HostCachePlan::Fill(fill) => match memory.grant(expert, fill.expanded_bytes, true)? {
                ExpertGrantAdmission::Granted(grant) => {
                    let loaded = Arc::new(load(grant)?);
                    let result = self
                        .cache
                        .cache
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .publish(fill, Arc::clone(&loaded), self.budget_bytes);
                    // Keep this owner outside the guard, including publication errors.
                    drop(loaded);
                    result
                }
                ExpertGrantAdmission::Declined(reason) => Ok(ExpertLease::Refused(reason)),
            },
        }
    }
}

impl WeightOffloadHostCache {
    pub(crate) fn new(
        retention_bytes: u64,
        memory: DerivedWeightMemory,
    ) -> std::result::Result<Self, &'static str> {
        checked_host_budget(retention_bytes)?;
        let inner = Arc::new(WeightOffloadHostCacheInner {
            cache: Mutex::new(HostExpertCache::default()),
            retention_bytes,
            memory,
            effective_retention: OnceLock::new(),
            banks: RwLock::new(BTreeMap::new()),
            fill: Mutex::new(()),
        });
        inner.memory.register_idle_cache(&inner);
        Ok(Self { inner })
    }

    /// Configured retention ceiling, never an idle reservation on Host capacity.
    pub(crate) fn retention_budget_bytes(&self) -> u64 {
        self.inner.retention_bytes
    }

    pub(crate) fn memory(&self) -> &DerivedWeightMemory {
        &self.inner.memory
    }

    pub(super) fn begin_operation(
        &self,
        mut representative: ExpertCacheKey,
        experts: usize,
        expanded_bytes: usize,
    ) -> Result<HostCacheOperation<'_>> {
        representative.expert = 0;
        let key = ExpertBankKey {
            representative,
            experts,
        };
        let budget_bytes = if let Some(&bytes) = self.inner.effective_retention.get() {
            bytes
        } else {
            let requested = effective_host_budget_u64(self.inner.retention_bytes)?;
            let candidate = checked_host_budget(requested).map_err(|reason| {
                EpError::Memory(nxrt_memory_api::MemoryError::InvalidRequest {
                    tier: nxrt_memory_api::Tier::Host.name(),
                    requested,
                    reason,
                })
            })?;
            // Resolve once on success. Invalid configuration leaves no policy
            // or payload state behind, so correcting it can be retried.
            *self.inner.effective_retention.get_or_init(|| candidate)
        };
        if budget_bytes == 0 {
            return Ok(HostCacheOperation {
                banks: HostBankSnapshot::Streaming,
                bank: Arc::new(ExpertBank {
                    key,
                    expanded_bytes,
                }),
                cache: &self.inner,
                budget_bytes,
            });
        }
        // The immutable policy needs no adoption/lifecycle locks. Registration
        // is cold; readers for known banks share the lock and compute concurrently.
        let mut banks = self
            .inner
            .banks
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let bank = if let Some(bank) = banks.get(&key).and_then(Weak::upgrade) {
            bank
        } else {
            drop(banks);
            let mut registry = self
                .inner
                .banks
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            registry.retain(|_, bank| bank.strong_count() != 0);
            let bank = registry
                .get(&key)
                .and_then(Weak::upgrade)
                .unwrap_or_else(|| {
                    let bank = Arc::new(ExpertBank {
                        key: key.clone(),
                        expanded_bytes,
                    });
                    registry.insert(key, Arc::downgrade(&bank));
                    bank
                });
            drop(registry);
            // Our strong reference keeps this registration live across the
            // write-to-read transition; another registrar cannot prune it.
            banks = self
                .inner
                .banks
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            bank
        };
        if bank.expanded_bytes != expanded_bytes {
            return Err(error(format!(
                "host expert bank layer {} ({} experts, {}-bit, block {}) changed expanded bytes from {} to {expanded_bytes} for the same source identity; use a distinct source layout",
                bank.key.representative.layer_id,
                bank.key.experts,
                bank.key.representative.bits,
                bank.key.representative.block_size,
                bank.expanded_bytes,
            )));
        }
        Ok(HostCacheOperation {
            banks: HostBankSnapshot::Registered(banks),
            bank,
            cache: &self.inner,
            budget_bytes,
        })
    }

    #[cfg(test)]
    pub(super) fn lease<F>(
        &self,
        key: ExpertCacheKey,
        expanded_bytes: usize,
        load: F,
    ) -> Result<ExpertLease>
    where
        F: FnOnce() -> Result<DequantizedExpert>,
    {
        let expert = key.expert;
        self.begin_operation(key, usize::MAX, expanded_bytes)?
            .lease(
                expert,
                &ExpertMemoryScope::OnDemand(self.memory()),
                |grant| {
                    let mut weights = load()?;
                    weights._grant = grant;
                    Ok(weights)
                },
            )
    }

    #[cfg(test)]
    pub(super) fn clear(&self) {
        let retired = {
            let mut cache = self
                .inner
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.release_residency();
            cache.history.clear();
            cache.owned_bytes = 0;
            cache.clock = 0;
            std::mem::take(&mut cache.entries)
        };
        drop(retired);
    }
}
