//! Observe the actual storage boundary without production instrumentation.
use super::*;
use nxrt_session::state::{
    ExactKvPrefixes, KvExport, KvRowStore, RowAppend, RowRead, RowReplacement, StoredKv,
};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
pub(super) struct StoreCounts {
    chunks: bool,
    prefixes: bool,
    prefix_forks: AtomicUsize,
    fail_fork: usize,
    leaf_forks: bool,
    decline_replacements: bool,
    imports: AtomicUsize,
    exports: AtomicUsize,
    exported_bytes: AtomicUsize,
    appends: AtomicUsize,
    reads: AtomicUsize,
    replacements: AtomicUsize,
    fail_read: AtomicUsize,
    fail_export: AtomicUsize,
}
impl StoreCounts {
    pub(super) fn with_prefix_forks(fail_fork: usize, leaf_forks: bool) -> Arc<Self> {
        Arc::new(Self {
            prefixes: true,
            fail_fork,
            leaf_forks,
            ..Self::default()
        })
    }
    pub(super) fn prefix_forks(&self) -> usize {
        self.prefix_forks.load(Ordering::Relaxed)
    }

    // Ordinary observers deliberately exercise singleton-only fallback.
    pub(super) fn chunks() -> Arc<Self> {
        Arc::new(Self {
            chunks: true,
            ..Self::default()
        })
    }

    pub(super) fn without_replacements() -> Arc<Self> {
        Arc::new(Self {
            decline_replacements: true,
            ..Self::default()
        })
    }

    pub(super) fn observe(
        self: &Arc<Self>,
        store: impl KvRowStore + 'static,
    ) -> Arc<dyn KvRowStore> {
        Arc::new(CountOperations {
            inner: store,
            counts: self.clone(),
        })
    }

    pub(super) fn exported_bytes(&self) -> usize {
        self.exported_bytes.load(Ordering::Relaxed)
    }
    pub(super) fn fail_on_export(&self, n: usize) {
        self.fail_export.store(n, Ordering::Relaxed);
    }
    pub(super) fn fail_on_read(&self, n: usize) {
        self.fail_read.store(n, Ordering::Relaxed);
    }
    pub(super) fn replacements(&self) -> usize {
        self.replacements.load(Ordering::Relaxed)
    }
    pub(super) fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }
    pub(super) fn calls(&self) -> (usize, usize, usize) {
        (
            self.imports.load(Ordering::Relaxed),
            self.exports.load(Ordering::Relaxed),
            self.appends.load(Ordering::Relaxed),
        )
    }
}

struct CountOperations<T> {
    inner: T,
    counts: Arc<StoreCounts>,
}

type StoreResult<T> = Result<T, nxrt_session::SessionError>;

impl<S: KvRowStore> KvRowStore for CountOperations<S> {
    fn supports_replacements(&self) -> bool {
        !self.counts.decline_replacements && self.inner.supports_replacements()
    }

    fn supports_chunks(&self) -> bool {
        self.counts.chunks && self.inner.supports_chunks()
    }

    fn import(
        &self,
        history: nxrt_ir::state::KvHistory,
        pair: &[Tensor; 2],
    ) -> StoreResult<Box<dyn StoredKv>> {
        self.counts.imports.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(CountOperations {
            inner: self.inner.import(history, pair)?,
            counts: self.counts.clone(),
        }))
    }
}

impl ExactKvPrefixes for CountOperations<Box<dyn StoredKv>> {
    fn fork_prefix(&self, rows: usize) -> StoreResult<Box<dyn StoredKv>> {
        let n = self.counts.prefix_forks.fetch_add(1, Ordering::Relaxed) + 1;
        if n == self.counts.fail_fork {
            return Err(nxrt_session::SessionError::UnsupportedExecutionState {
                reason: format!("injected failure at prefix fork {n}"),
            });
        }
        let inner = self.inner.exact_prefixes().unwrap().fork_prefix(rows)?;
        Ok(Box::new(Self {
            inner,
            counts: if self.counts.leaf_forks {
                Arc::default()
            } else {
                self.counts.clone()
            },
        }))
    }
}

impl StoredKv for CountOperations<Box<dyn StoredKv>> {
    fn exact_prefixes(&self) -> Option<&dyn ExactKvPrefixes> {
        (self.counts.prefixes && self.inner.exact_prefixes().is_some()).then_some(self)
    }

    fn check_projected_growth(&self, next: nxrt_ir::state::KvHistory) -> StoreResult<()> {
        self.inner.check_projected_growth(next)
    }

    fn supports_exact_export(&self) -> bool {
        self.inner.supports_exact_export()
    }

    fn read(&self, request: RowRead<'_>) -> StoreResult<()> {
        let n = self.counts.reads.fetch_add(1, Ordering::Relaxed) + 1;
        self.inner.read(request)?;
        if self.counts.fail_read.load(Ordering::Relaxed) == n {
            return Err(nxrt_session::SessionError::UnsupportedExecutionState {
                reason: format!("injected failure after read {n}"),
            });
        }
        Ok(())
    }
    fn export_into(&self, mut destination: KvExport<'_>) -> StoreResult<()> {
        let n = self.counts.exports.fetch_add(1, Ordering::Relaxed) + 1;
        if self.counts.fail_export.load(Ordering::Relaxed) == n {
            destination
                .head_mut(0, 0)?
                .into_iter()
                .flatten()
                .next()
                .unwrap()
                .fill(0xab);
            return Err(nxrt_session::SessionError::UnsupportedExecutionState {
                reason: format!(
                    "injected failure after writing first requested head on export {n}"
                ),
            });
        }
        let h = destination.history();
        let bytes = destination
            .head_mut(0, 0)?
            .into_iter()
            .flatten()
            .map(|field| field.len())
            .sum::<usize>();
        self.inner.export_into(destination)?;
        self.counts
            .exported_bytes
            .fetch_add(h.batch * h.heads * bytes, Ordering::Relaxed);
        Ok(())
    }

    fn replace(&self, request: RowReplacement<'_>) -> StoreResult<Box<dyn StoredKv>> {
        self.counts.replacements.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(Self {
            inner: self.inner.replace(request)?,
            counts: self.counts.clone(),
        }))
    }

    fn append(&self, request: RowAppend<'_>) -> StoreResult<Box<dyn StoredKv>> {
        self.counts.appends.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(Self {
            inner: self.inner.append(request)?,
            counts: self.counts.clone(),
        }))
    }
}
