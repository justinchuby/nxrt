//! Observe the actual storage boundary without production instrumentation.
use super::*;
use nxrt_session::state::{KvRowStore, RowAppend, RowRead, RowReplacement, StoredKv};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
pub(super) struct StoreCounts {
    chunks: bool,
    imports: AtomicUsize,
    exports: AtomicUsize,
    exported_bytes: AtomicUsize,
    appends: AtomicUsize,
    reads: AtomicUsize,
    replacements: AtomicUsize,
    fail_read: AtomicUsize,
}
impl StoreCounts {
    // Ordinary observers deliberately exercise singleton-only fallback.
    pub(super) fn chunks() -> Arc<Self> {
        Arc::new(Self {
            chunks: true,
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
        self.inner.supports_replacements()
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

impl StoredKv for CountOperations<Box<dyn StoredKv>> {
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
    fn export(&self) -> StoreResult<[Tensor; 2]> {
        self.counts.exports.fetch_add(1, Ordering::Relaxed);
        let pair = self.inner.export()?;
        for field in &pair {
            self.counts
                .exported_bytes
                .fetch_add(field.try_as_host_bytes()?.len(), Ordering::Relaxed);
        }
        Ok(pair)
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
