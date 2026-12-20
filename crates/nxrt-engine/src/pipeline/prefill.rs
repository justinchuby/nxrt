//! Exact prefill replay for deterministic, invocation-local Host components.
//! One loaded graph inventory owns the cache. Workers share only detached
//! snapshots, never provider buffers or writable request values.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use nxrt_model_io::{DataType, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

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

pub(super) struct PrefillCache {
    budget: u64,
    scope: ProcessorAllocationScope,
    entries: Mutex<VecDeque<Arc<Entry>>>,
}

impl PrefillCache {
    pub(super) fn new(budget: u64, scope: ProcessorAllocationScope) -> Self {
        Self {
            budget,
            scope,
            entries: Mutex::default(),
        }
    }

    pub(super) fn run(
        &self,
        component: &str,
        inputs: &[(&str, &Value)],
        execute: impl FnOnce() -> anyhow::Result<Outputs>,
    ) -> anyhow::Result<Outputs> {
        if self.budget == 0 || !inputs.iter().any(|(_, v)| v.shape().contains(&0)) {
            return execute();
        }
        // Compare exact names, dtypes, extents and bytes. Never hold the lock
        // across provider, tensor access or memory authority callbacks.
        let candidates = self
            .entries
            .lock()
            .ok()
            .map(|q| q.clone())
            .unwrap_or_default();
        if let Some(hit) = candidates
            .iter()
            .find(|entry| entry.matches(component, inputs))
        {
            let replay = hit.replay(&self.scope);
            if let Ok(mut entries) = self.entries.lock()
                && let Some(index) = entries.iter().position(|e| Arc::ptr_eq(e, hit))
                && let Some(entry) = entries.remove(index)
                && replay.is_some()
            {
                entries.push_front(entry);
            }
            // Reclaim unfunded hits before running the ordinary path. The
            // candidate snapshot keeps the last grant alive outside the lock.
            drop(candidates);
            return match replay {
                Some(outputs) => Ok(outputs),
                None => execute(),
            };
        }
        drop(candidates);
        let outputs = execute()?;
        self.remember(component, inputs, &outputs);
        Ok(outputs)
    }

    fn remember(
        &self,
        component: &str,
        inputs: &[(&str, &Value)],
        outputs: &Outputs,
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
        let grant = self
            .scope
            .reserve_external(bytes, ProcessorAllocationRole::History)
            .ok()?;
        let entry = Arc::new(Entry {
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
        // Bound lookup work even for components with tiny or empty tensors.
        const MAX_ENTRIES: usize = 32;
        let mut entries = self.entries.lock().ok()?;
        let mut remaining = self.budget - bytes;
        let keep = entries
            .iter()
            .take(MAX_ENTRIES - 1)
            .map_while(|e| {
                remaining = remaining.checked_sub(e.grant.bytes())?;
                Some(())
            })
            .count();
        let evicted = entries.split_off(keep);
        entries.push_front(entry);
        drop(entries);
        drop(evicted);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn exact_inputs_and_private_outputs_survive_eviction() -> anyhow::Result<()> {
        // An empty history plus one scalar in and one scalar out per entry.
        let cache = PrefillCache::new(32, ProcessorAllocationScope::standalone(4096));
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
        assert_eq!(calls.get(), 9);
        assert_eq!(hit[0].1.to_vec_i64()?, [1]);
        Ok(())
    }

    #[test]
    fn replay_denial_releases_entry_before_retry() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(8);
        let cache = PrefillCache::new(8, scope.clone());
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
            let cache = PrefillCache::new(budget, ProcessorAllocationScope::standalone(authority));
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
