//! Host storage policy for managed generation. An explicit slot binding wins.
use super::*;
use crate::{memory_authority::EngineMemoryGovernor, native_decode::PagedKvStore};
use nxrt_ir::state::KvHistory;
use nxrt_kv::LayerTensorConfig;
use nxrt_session::{
    SessionError,
    state::{KvBlocks, KvImport, KvRowAccess, KvRowStore, StoredKv},
};

/// Physical storage for unbound KV slots in a managed generation engine.
/// This policy does not change tensor graphs or the package's logical types.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ManagedKvStorage {
    /// Keep the full pair in ordinary Host tensors.
    #[default]
    Dense,
    /// Give each independent history a growable FP32 page pool. Forks share it.
    Paged,
    /// Use capacity-sized FP32 banks with copy on divergence.
    Contiguous,
}

pub(super) fn paged_pool(
    memory: &EngineMemoryGovernor,
    geometry: LayerTensorConfig,
    rows_per_page: NonZeroUsize,
    initial_pages: NonZeroUsize,
) -> Result<PagedKvStore> {
    ensure!(
        geometry.validate() && nxrt_kv::PageId::try_from(initial_pages.get()).is_ok(),
        "invalid paged KV geometry {geometry:?} or page count {initial_pages}, use positive dimensions and a 32-bit page count"
    );
    let cache = nxrt_kv::PagedKvCache::new_leased(
        rows_per_page.get(),
        nxrt_kv::KvQuantConfig::homogeneous(nxrt_kv::KvDType::F32, 1),
        vec![geometry],
        initial_pages.get(),
        memory,
        nxrt_memory_api::Tier::Host,
        crate::engine::Holder::PipelineKvPool.id(),
    )
    .with_context(|| format!(
        "reserve {initial_pages} Host KV pages of {rows_per_page} rows for {geometry:?}, check geometry and Host memory budget"
    ))?;
    PagedKvStore::new(cache)
}

/// Pool lifetime follows the imported root and its descendants. The engine
/// keeps no high-water allocation after the last branch or snapshot drops.
pub(super) struct HistoryPages {
    pub memory: EngineMemoryGovernor,
    pub rows: NonZeroUsize,
}

impl HistoryPages {
    fn pool(&self, history: KvHistory) -> nxrt_ep_api::Result<PagedKvStore> {
        let layer = self.geometry(history)?;
        let initial = NonZeroUsize::new(history.length.div_ceil(self.rows.get()))
            .unwrap_or(NonZeroUsize::MIN);
        paged_pool(&self.memory, layer, self.rows, initial).map_err(|error| {
            nxrt_ep_api::EpError::Backend {
                operation: "allocating managed paged KV history",
                source: error.into_boxed_dyn_error(),
            }
        })
    }

    fn geometry(&self, h: KvHistory) -> nxrt_ep_api::Result<LayerTensorConfig> {
        let layer = LayerTensorConfig::with_widths(h.heads, h.key_width, h.value_width);
        let quant = nxrt_kv::KvQuantConfig::homogeneous(nxrt_kv::KvDType::F32, 1);
        let bytes =
            nxrt_kv::PageTable::planned_pool_bytes(self.rows.get(), 1, &[layer], Some(&quant));
        if h.batch != 1 || !layer.validate() || bytes > isize::MAX as u64 {
            return Err(nxrt_ep_api::EpError::KernelFailed(format!(
                "managed paged KV needs one lane and addressable pages, got {h:?} and {} rows per page, use dense storage or reduce page_size",
                self.rows
            )));
        }
        Ok(layer)
    }
}

impl KvRowStore for HistoryPages {
    fn supports_replacements(&self) -> bool {
        true
    }
    fn supports_chunks(&self) -> bool {
        true
    }
    fn supports_import_prefixes(&self) -> bool {
        true
    }

    fn check_exact_import(&self, history: KvHistory) -> Result<KvImport, SessionError> {
        self.geometry(history)?;
        Ok(KvImport::Blocks(self.rows))
    }

    fn import(
        &self,
        history: KvHistory,
        tensors: &[Tensor; 2],
    ) -> Result<Box<dyn StoredKv>, SessionError> {
        self.pool(history)?.import(history, tensors)
    }

    fn row_import_access(&self) -> Option<KvRowAccess<'_>> {
        Some(KvRowAccess::INDEPENDENT)
    }

    fn import_rows(
        &self,
        h: KvHistory,
        rows: &dyn nxrt_ep_api::state_region::KvRowReader,
    ) -> Result<Box<dyn StoredKv>, SessionError> {
        self.pool(h)?.import_rows(h, rows)
    }

    fn import_blocks(&self, source: KvBlocks<'_>) -> Result<Box<dyn StoredKv>, SessionError> {
        self.pool(source.history())?.import_blocks(source)
    }
}
