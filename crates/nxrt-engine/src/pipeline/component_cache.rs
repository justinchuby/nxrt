//! Exact input replay for deterministic, invocation-local Host components.
//! One loaded graph inventory owns the cache. Workers share only detached
//! snapshots, never provider buffers or writable request values.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use nxrt_model_io::{DataType, Value};
use std::collections::{HashSet, VecDeque};
use std::hash::{BuildHasher, Hash, Hasher, RandomState};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

type Outputs = Vec<(String, Value)>;

struct Tensor {
    name: String,
    dtype: DataType,
    shape: Vec<i64>,
    data: Vec<u8>,
}

impl Tensor {
    fn capture(name: &str, value: &Value) -> Option<Self> {
        let source = value.as_raw_bytes().ok()?;
        let mut data = Vec::new();
        data.try_reserve_exact(source.len()).ok()?;
        data.extend_from_slice(source);
        Some(Self {
            name: name.to_owned(),
            dtype: value.dtype(),
            shape: value.shape().to_vec(),
            data,
        })
    }

    fn matches(&self, name: &str, value: &Value) -> bool {
        self.name == name
            && self.dtype == value.dtype()
            && self.shape == value.shape()
            && value.as_raw_bytes().is_ok_and(|raw| raw == self.data)
    }
}

struct Entry {
    fingerprint: u64,
    component: String,
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
    grant: ProcessorExternalAdmission,
}

impl Entry {
    fn matches(&self, component: &str, inputs: &[(&str, &Value)]) -> bool {
        self.component == component
            && self.inputs.len() == inputs.len()
            && self
                .inputs
                .iter()
                .zip(inputs)
                .all(|(stored, (name, value))| stored.matches(name, value))
    }

    fn replay(&self, scope: &ProcessorAllocationScope) -> Option<Outputs> {
        // A downstream consumer can mutate a carry. Give it an independent
        // allocation and let the grant follow the returned values.
        let bytes = self.outputs.iter().map(|t| t.data.len() as u64).sum();
        let grant = Arc::new(
            scope
                .reserve_external(bytes, ProcessorAllocationRole::Output)
                .ok()?,
        );
        self.outputs
            .iter()
            .map(|t| {
                let mut copy = Vec::new();
                copy.try_reserve_exact(t.data.len()).ok()?;
                copy.extend_from_slice(&t.data);
                let value = Value::from_raw_bytes(copy, &t.shape, t.dtype)
                    .ok()?
                    .with_owner(grant.clone())
                    .ok()?;
                Some((t.name.clone(), value))
            })
            .collect()
    }
}

// Fingerprints select candidates and coordinate overlapping calls. A collision
// can delay a request but never authorizes reuse without Entry::matches.
#[derive(Default)]
struct Pending {
    hasher: RandomState,
    keys: Mutex<HashSet<u64>>,
    changed: Condvar,
}

struct Claim<'a>(&'a Pending, u64);

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        if let Ok(mut keys) = self.0.keys.lock() {
            keys.remove(&self.1);
        }
        self.0.changed.notify_all();
    }
}

impl Pending {
    fn fingerprint(&self, component: &str, inputs: &[(&str, &Value)]) -> Option<u64> {
        let mut h = self.hasher.build_hasher();
        component.hash(&mut h);
        for (name, value) in inputs {
            name.hash(&mut h);
            value.dtype().hash(&mut h);
            value.shape().hash(&mut h);
            value.as_raw_bytes().ok()?.hash(&mut h);
        }
        Some(h.finish())
    }

    fn claim(&self, key: u64) -> Option<Claim<'_>> {
        let mut keys = self.keys.lock().ok()?;
        if keys.contains(&key) {
            // Never tie worker availability indefinitely to another request.
            (keys, _) = self
                .changed
                .wait_timeout_while(keys, Duration::from_secs(3), |active| active.contains(&key))
                .ok()?;
        }
        if !keys.insert(key) {
            return None;
        }
        Some(Claim(self, key))
    }
}

pub(super) struct ComponentCache {
    pending: Pending,
    budget: u64,
    scope: ProcessorAllocationScope,
    entries: Mutex<VecDeque<Arc<Entry>>>,
}

impl ComponentCache {
    pub(super) fn new(budget: u64, scope: ProcessorAllocationScope) -> Self {
        Self {
            budget,
            scope,
            pending: Pending::default(),
            entries: Mutex::default(),
        }
    }

    pub(super) fn run(
        &self,
        component: &str,
        inputs: &[(&str, &Value)],
        execute: impl FnOnce() -> anyhow::Result<Outputs>,
    ) -> anyhow::Result<Outputs> {
        if self.budget == 0 {
            return execute();
        }
        let Some(key) = self.pending.fingerprint(component, inputs) else {
            return execute();
        };
        // Warm hits do not wait for other readers. Recheck after claiming a
        // miss because another worker may have published in the meantime.
        let hit = self.lookup(key, component, inputs);
        let claim = if hit.is_none() {
            self.pending.claim(key)
        } else {
            None
        };
        if let Some(hit) = hit.or_else(|| self.lookup(key, component, inputs)) {
            drop(claim);
            let replay = hit.replay(&self.scope);
            if let Ok(mut entries) = self.entries.lock()
                && let Some(index) = entries.iter().position(|e| Arc::ptr_eq(e, &hit))
                && let Some(entry) = entries.remove(index)
                && replay.is_some()
            {
                entries.push_front(entry);
            }
            // Reclaim unfunded hits before running the ordinary path. The
            // hit keeps the last grant alive outside the lock.
            drop(hit);
            return match replay {
                Some(outputs) => Ok(outputs),
                None => execute(),
            };
        }
        let outputs = execute()?;
        if claim.is_some() {
            self.remember(key, component, inputs, &outputs);
        }
        Ok(outputs)
    }

    fn lookup(&self, key: u64, component: &str, inputs: &[(&str, &Value)]) -> Option<Arc<Entry>> {
        // Keep unrelated grants available for eviction during large comparisons.
        // Tensor access and final grant drops must stay outside the mutex.
        let candidates: Vec<_> = self
            .entries
            .lock()
            .ok()?
            .iter()
            .filter(|entry| entry.fingerprint == key)
            .cloned()
            .collect();
        candidates
            .into_iter()
            .find(|entry| entry.matches(component, inputs))
    }

    fn remember(
        &self,
        fingerprint: u64,
        component: &str,
        inputs: &[(&str, &Value)],
        outputs: &[(String, Value)],
    ) -> Option<()> {
        let bytes = inputs
            .iter()
            .map(|(_, v)| *v)
            .chain(outputs.iter().map(|(_, v)| v))
            .try_fold(0_u64, |size, v| {
                size.checked_add(v.as_raw_bytes().ok()?.len() as u64)
            })?;
        if bytes == 0 || bytes > self.budget {
            return None;
        }
        let reserve = || {
            self.scope
                .reserve_external(bytes, ProcessorAllocationRole::History)
        };
        let grant = match reserve() {
            Ok(grant) => grant,
            Err(_) => {
                // A full cache may itself prevent admission. Only retire
                // entries the replacement would displace, then retry once.
                let evicted = self.trim_for(&mut *self.entries.lock().ok()?, bytes);
                if evicted.is_empty() {
                    return None;
                }
                drop(evicted);
                reserve().ok()?
            }
        };
        let entry = Arc::new(Entry {
            fingerprint,
            component: component.to_owned(),
            inputs: inputs
                .iter()
                .map(|(name, value)| Tensor::capture(name, value))
                .collect::<Option<_>>()?,
            outputs: outputs
                .iter()
                .map(|(name, value)| Tensor::capture(name, value))
                .collect::<Option<_>>()?,
            grant,
        });
        // A different worker may have published while we copied the tensors.
        let mut entries = self.entries.lock().ok()?;
        let evicted = self.trim_for(&mut entries, bytes);
        entries.push_front(entry);
        drop(entries);
        drop(evicted);
        Some(())
    }

    fn trim_for(&self, entries: &mut VecDeque<Arc<Entry>>, bytes: u64) -> VecDeque<Arc<Entry>> {
        const MAX_ENTRIES: usize = 32;
        let mut remaining = self.budget - bytes;
        let keep = entries
            .iter()
            .take(MAX_ENTRIES - 1)
            .map_while(|e| {
                remaining = remaining.checked_sub(e.grant.bytes())?;
                Some(())
            })
            .count();
        entries.split_off(keep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn concurrent_first_calls_share_one_publication() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let cache = ComponentCache::new(4096, ProcessorAllocationScope::standalone(8192));
        let calls = AtomicUsize::new(0);
        let ready = Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let empty = Value::from_slice_i64(&[], &[0]).unwrap();
                    ready.wait();
                    let outputs = cache
                        .run("a", &[("past", &empty)], || {
                            calls.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(20));
                            Ok(vec![("out".into(), Value::from_slice_i64(&[7], &[1])?)])
                        })
                        .unwrap();
                    assert_eq!(outputs[0].1.to_vec_i64().unwrap(), [7]);
                });
            }
        });
        assert_eq!(calls.into_inner(), 1);
        assert!(cache.pending.keys.lock().unwrap().is_empty());
    }

    #[test]
    fn timeout_cannot_release_another_claim_or_publish() -> anyhow::Result<()> {
        let cache = ComponentCache::new(4096, ProcessorAllocationScope::standalone(8192));
        let empty = Value::from_slice_i64(&[], &[0])?;
        let inputs = [("past", &empty)];
        let owner = cache
            .pending
            .claim(cache.pending.fingerprint("a", &inputs).unwrap())
            .unwrap();
        let other = Value::from_slice_i64(&[], &[1, 0])?;
        let distinct = cache
            .pending
            .claim(cache.pending.fingerprint("a", &[("past", &other)]).unwrap())
            .unwrap();
        drop(distinct);
        cache.run("a", &inputs, || {
            Ok(vec![("out".into(), Value::from_slice_i64(&[5], &[1])?)])
        })?;
        assert!(cache.entries.lock().unwrap().is_empty());
        assert!(cache.pending.keys.lock().unwrap().contains(&owner.1));
        drop(owner);
        assert!(cache.run("a", &inputs, || anyhow::bail!("failed")).is_err());
        assert!(cache.pending.keys.lock().unwrap().is_empty());
        cache.run("a", &inputs, || {
            Ok(vec![("out".into(), Value::from_slice_i64(&[7], &[1])?)])
        })?;
        assert_eq!(cache.entries.lock().unwrap().len(), 1);
        Ok(())
    }

    #[test]
    fn exact_inputs_and_private_outputs_survive_eviction() -> anyhow::Result<()> {
        // An empty history plus one scalar in and one scalar out per entry.
        let cache = ComponentCache::new(32, ProcessorAllocationScope::standalone(4096));
        let empty = Value::from_slice_i64(&[], &[1, 0])?;
        let live = Value::from_slice_i64(&[3], &[1, 1])?;
        let calls = Cell::new(0);
        let run = |component: &str, history: &Value, name: &str, data: &Value| {
            cache.run(component, &[("past", history), (name, data)], || {
                calls.set(calls.get() + 1);
                Ok(vec![(
                    "out".into(),
                    Value::from_slice_i64(&[calls.get()], &[1])?,
                )])
            })
        };
        let a = Value::from_slice_i64(&[5], &[1])?;
        let b = Value::from_slice_i64(&[6], &[1])?;
        let first = run("a", &empty, "x", &a)?;
        run("a", &empty, "x", &b)?;
        let hit = run("a", &empty, "x", &a)?;
        assert_eq!(calls.get(), 2);
        assert_ne!(
            first[0].1.as_raw_bytes()?.as_ptr(),
            hit[0].1.as_raw_bytes()?.as_ptr()
        );
        first[0].1.copy_from_host(&b)?;
        let separate = run("a", &empty, "x", &a)?;
        separate[0].1.copy_from_host(&b)?;
        run("b", &empty, "x", &a)?;
        assert_eq!(run("a", &empty, "x", &a)?[0].1.to_vec_i64()?, [1]);
        assert_eq!(calls.get(), 3);
        run("a", &empty, "x", &b)?;
        assert_eq!(calls.get(), 4, "least recent entry must have been evicted");
        run("a", &empty, "y", &b)?;
        run("a", &empty, "y", &Value::from_slice_i64(&[6], &[1, 1])?)?;
        run(
            "a",
            &empty,
            "y",
            &Value::from_raw_bytes(6_i64.to_ne_bytes().to_vec(), &[1, 1], DataType::Uint64)?,
        )?;
        run("a", &live, "x", &a)?;
        run("a", &live, "x", &a)?;
        assert_eq!(
            calls.get(),
            8,
            "nonempty inputs also require exact equality"
        );
        assert_eq!(hit[0].1.to_vec_i64()?, [1]);
        Ok(())
    }

    #[test]
    fn fingerprint_collision_still_requires_exact_inputs() -> anyhow::Result<()> {
        let cache = ComponentCache::new(128, ProcessorAllocationScope::standalone(256));
        let empty = Value::from_slice_i64(&[], &[0])?;
        let x = Value::from_slice_i64(&[1], &[1])?;
        let y = Value::from_slice_i64(&[2], &[1])?;
        let inputs = [("past", &empty), ("value", &x)];
        let other = [("past", &empty), ("value", &y)];
        let key = cache.pending.fingerprint("a", &inputs).unwrap();
        cache
            .remember(
                key,
                "a",
                &other,
                &[("out".into(), Value::from_slice_i64(&[2], &[1])?)],
            )
            .unwrap();
        assert!(cache.lookup(key, "a", &other).is_some());
        assert!(cache.lookup(key, "a", &inputs).is_none());
        let result = cache.run("a", &inputs, || {
            Ok(vec![("out".into(), Value::from_slice_i64(&[1], &[1])?)])
        })?;
        assert_eq!(result[0].1.to_vec_i64()?, [1]);
        assert!(cache.lookup(key, "a", &other).is_some());
        assert!(cache.lookup(key, "a", &inputs).is_some());
        Ok(())
    }

    #[test]
    fn full_host_scope_can_replace_a_cold_entry() -> anyhow::Result<()> {
        // Two 16-byte snapshots plus room for an 8-byte replay, but not
        // enough for a third snapshot until an old grant is returned.
        let cache = ComponentCache::new(32, ProcessorAllocationScope::standalone(40));
        let empty = Value::from_slice_i64(&[], &[0])?;
        let calls = Cell::new(0);
        let run = |n: i64| -> anyhow::Result<()> {
            let input = Value::from_slice_i64(&[n], &[1])?;
            let outputs = cache.run("c", &[("past", &empty), ("x", &input)], || {
                calls.set(calls.get() + 1);
                Ok(vec![("out".into(), Value::from_slice_i64(&[n], &[1])?)])
            })?;
            assert_eq!(outputs[0].1.to_vec_i64()?, [n]);
            Ok(())
        };
        for n in [1, 2, 1, 3, 3, 1] {
            run(n)?;
        }
        assert_eq!(calls.get(), 3, "the new and most recent entries must hit");
        run(2)?;
        assert_eq!(calls.get(), 4, "only the oldest entry should be replaced");
        Ok(())
    }

    #[test]
    fn replay_denial_releases_entry_before_retry() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(8);
        let cache = ComponentCache::new(8, scope.clone());
        let history = Value::from_slice_i64(&[], &[0])?;
        let inputs = [("empty", &history)];
        cache.run("c", &inputs, || {
            Ok(vec![("out".into(), Value::from_slice_i64(&[1], &[1])?)])
        })?;
        assert_eq!(cache.entries.lock().unwrap().len(), 1);
        cache.run("c", &inputs, || {
            let _grant = scope.reserve_external(8, ProcessorAllocationRole::Output)?;
            Ok(vec![])
        })?;
        assert!(cache.entries.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn failed_execution_and_unfunded_results_do_not_publish() -> anyhow::Result<()> {
        let history = Value::from_slice_i64(&[], &[0])?;
        for (budget, authority) in [(7, 4096), (4096, 7)] {
            let cache =
                ComponentCache::new(budget, ProcessorAllocationScope::standalone(authority));
            let inputs = [("empty", &history)];
            assert!(cache.run("c", &inputs, || anyhow::bail!("failed")).is_err());
            for n in [3, 4] {
                let output = cache.run("c", &inputs, || {
                    Ok(vec![("out".into(), Value::from_slice_i64(&[n], &[1])?)])
                })?;
                assert_eq!(output[0].1.to_vec_i64()?, [n]);
            }
            assert!(cache.entries.lock().unwrap().is_empty());
        }
        Ok(())
    }
}
