//! Price one private, contiguous candidate. No page walk or reservation.
use super::PagedHistory;
use anyhow::{Context, Result, ensure};
use nxrt_kv::PageTable;
use std::num::NonZeroUsize;

/// KV payload for a prefix fork followed by one nonempty staged chunk.
/// The fork itself shares every page, including the last partial page.
/// This estimate excludes metadata, carry, rollback scratch, tier movement
/// and provider replicas. The pool still admits each allocation separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct PagedForkCost {
    shared_pages: usize,
    tail_rows: usize,
    private_pages: usize,
    page_bytes: u64,
}

impl PagedForkCost {
    /// Full pages still shared with the source after the first write.
    pub fn shared_pages(self) -> usize {
        self.shared_pages
    }

    /// Live prefix rows in the page detached on write. Zero at a boundary.
    pub fn tail_rows(self) -> usize {
        self.tail_rows
    }

    /// Payload copied from the source, including unused space in the tail.
    pub fn cow_bytes(self) -> u64 {
        if self.tail_rows == 0 {
            0
        } else {
            self.page_bytes
        }
    }

    /// Candidate pages, including the detached tail if present.
    pub fn private_pages(self) -> usize {
        self.private_pages
    }

    /// Total private payload at full staging, before accepting any cut.
    /// Already includes the destination of the copy reported by cow_bytes.
    pub fn private_bytes(self) -> u64 {
        self.private_pages as u64 * self.page_bytes
    }

    /// Reject a write that would copy every nonempty prefix row.
    pub fn require_no_full_copy(self) -> Result<()> {
        ensure!(
            self.tail_rows == 0 || self.shared_pages > 0,
            "all {} prefix rows occupy one partial KV page, allow a {} byte copy or choose a page-aligned cut",
            self.tail_rows,
            self.page_bytes
        );
        Ok(())
    }
}

impl PagedHistory {
    /// Estimate the fork at a retained contiguous cut and the first write.
    /// Keep this pin and use the same cut and chunk length for admission.
    /// Independently published steps each need a separate estimate.
    pub fn fork_cost(&self, cut: usize, append: NonZeroUsize) -> Result<PagedForkCost> {
        let mut loan = self.store.borrow()?;
        let cache = loan.cache();
        cache.validate_fork(self.sequence, cut)?;
        cache.validate_attention_cut(self.sequence, cut, 0, 0)?;
        let table = &cache.page_table;
        let size = table.page_size;
        let end = cut
            .checked_add(append.get())
            .context("paged fork position overflow, reduce the chunk length")?;
        let shared_pages = cut / size;
        let private_pages = end.div_ceil(size) - shared_pages;
        let page_bytes = PageTable::planned_pool_bytes(
            size,
            1,
            &table.layer_configs,
            table.quant_config.as_ref(),
        );
        ensure!(
            page_bytes != u64::MAX && page_bytes.checked_mul(private_pages as u64).is_some(),
            "paged fork payload overflow, reduce the page size or chunk length"
        );
        Ok(PagedForkCost {
            shared_pages,
            tail_rows: cut % size,
            private_pages,
            page_bytes,
        })
    }
}
