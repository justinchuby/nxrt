//! Host storage policy for managed generation. An explicit slot binding wins.
use super::*;
use crate::{memory_authority::EngineMemoryGovernor, native_decode::PagedKvStore};
use nxrt_ir::state::KvHistory;
use nxrt_kv::LayerTensorConfig;
use nxrt_session::{
    SessionError,
    state::{HostTransferFootprint, KvBlocks, KvImport, KvRowAccess, KvRowStore, StoredKv},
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
    fn initial_pages(&self, history: KvHistory) -> NonZeroUsize {
        NonZeroUsize::new(history.length.div_ceil(self.rows.get())).unwrap_or(NonZeroUsize::MIN)
    }

    fn pool(&self, history: KvHistory) -> nxrt_ep_api::Result<PagedKvStore> {
        let layer = self.geometry(history)?;
        let initial = self.initial_pages(history);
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

    fn import_footprint(&self, h: KvHistory) -> Result<HostTransferFootprint, SessionError> {
        self.geometry(h)?;
        Ok(PagedKvStore::page_footprint(
            h,
            self.rows.get(),
            self.initial_pages(h).get(),
        )?)
    }

    fn imported_append_footprint(
        &self,
        h: KvHistory,
        rows: NonZeroUsize,
    ) -> Result<nxrt_session::state::KvAppendFootprint, SessionError> {
        self.geometry(h)?;
        // The lazy pool already charges at least one page at import.
        Ok(PagedKvStore::append_cost(
            h,
            rows,
            self.rows.get(),
            self.initial_pages(h).get(),
            false,
        )?)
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

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_memory_api::Tier;
    use nxrt_memory_governor::MemoryGovernor;

    #[test]
    fn paged_import_footprint_matches_the_host_grant() -> anyhow::Result<()> {
        let pages = HistoryPages {
            memory: EngineMemoryGovernor::new(
                crate::DeviceMemoryAuthority::new(crate::DeviceCompatibilityDomain::Host, 0),
                144,
                0,
            ),
            rows: 3.try_into()?,
        };
        // Every independent root starts with at least one page. A partially
        // occupied second page still needs the whole allocation.
        let h = KvHistory {
            batch: 1,
            heads: 2,
            key_width: 1,
            value_width: 2,
            length: 0,
        };
        for (length, bytes) in [(0, 72), (1, 72), (3, 72), (4, 144), (6, 144), (7, 216)] {
            let h = KvHistory { length, ..h };
            let cost = pages.import_footprint(h)?;
            assert_eq!(pages.memory.used(Tier::Host), 0);
            assert_eq!(cost.retained_bytes, bytes);
            assert_eq!(cost.scratch_bytes, if length == 0 { 0 } else { 24 });
            let root = pages.pool(h);
            if bytes <= 144 {
                let root = root?;
                assert_eq!(pages.memory.used(Tier::Host), bytes);
                drop(root);
            } else {
                assert!(root.is_err());
            }
            assert_eq!(pages.memory.used(Tier::Host), 0);
        }
        #[cfg(target_pointer_width = "64")]
        assert!(
            pages
                .import_footprint(KvHistory {
                    length: usize::MAX,
                    ..h
                })
                .is_err()
        );
        Ok(())
    }
}
