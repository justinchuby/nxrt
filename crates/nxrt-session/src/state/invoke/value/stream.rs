//! Exact logical rows independent of page size, bank stride or file framing.
//! Each row contains batch-major, then head-major K followed by V, FP32 LE.
//! A receiver can therefore consume any whole number of rows per import.
use super::*;
use std::io::{Read, Write};

pub(super) enum Source<'a> {
    Pin(&'a dyn StoredKv),
    Rows(&'a mut dyn Read),
}

impl Source<'_> {
    pub(super) fn export_into(&mut self, mut dst: KvExport<'_>) -> Result<()> {
        let reader = match self {
            Self::Pin(value) => return value.export_into(dst),
            Self::Rows(reader) => reader,
        };
        let h = dst.history();
        for (offset, row) in dst.rows().enumerate() {
            for b in 0..h.batch {
                for head in 0..h.heads {
                    for (field, width) in dst
                        .head_mut(b, head)?
                        .into_iter()
                        .zip([h.key_width, h.value_width])
                    {
                        let field = field.expect("row imports always require both fields");
                        let bytes = width * size_of::<f32>();
                        reader
                            .read_exact(&mut field[offset * bytes..][..bytes])
                            .map_err(|source| crate::SessionError::KvRowIo {
                                operation: "read",
                                row,
                                source,
                            })?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl KvOwner {
    fn row_import_cost(&self, h: KvHistory, offer: KvImport) -> Result<HostTransferFootprint> {
        let cost = self.import_footprint(h)?;
        // Dense receivers retain the decoded pair. A store copies it.
        let rows = match offer {
            KvImport::Pair if self.0.store.is_some() => h.length,
            KvImport::Blocks(n) => h.length.min(n.get()),
            _ => 0,
        };
        cost.with_staging(kv_export_bytes(KvHistory { length: rows, ..h })?)
    }

    fn check_row_cost(
        &self,
        h: KvHistory,
        offer: KvImport,
        bound: Option<HostTransferFootprint>,
    ) -> Result<()> {
        if let Some(limit) = bound {
            let cost = self.row_import_cost(h, offer)?;
            if cost.retained_bytes > limit.retained_bytes
                || cost.scratch_bytes > limit.scratch_bytes
            {
                return Err(rejected(format!(
                    "KV row import needs {cost:?}, exceeding {limit:?}, replan the restore"
                )));
            }
        }
        Ok(())
    }
}

impl SharedStateInput {
    /// Forecast a row stream, including staging at the destination block
    /// size. A live pin can have a cheaper route than the same rows on disk.
    pub fn kv_row_import_footprint(&self, h: KvHistory) -> Result<HostTransferFootprint> {
        let (owner, offer) = self.exact_receiver(h)?;
        owner.row_import_cost(h, offer)
    }

    /// Restore exactly one logical FP32 history written by
    /// [StateValue::write_kv_rows]. Read-ahead stops at the last row.
    /// The store receives a private bank or its negotiated block size.
    /// A pair-only store requires the full Host pair.
    pub fn read_kv_rows(
        &self,
        h: KvHistory,
        allocator: &HostTensorAllocator,
        reader: &mut dyn Read,
    ) -> Result<StateValue> {
        self.read_kv_rows_with_limit(h, allocator, reader, None)
    }

    /// Enforce a previous [Self::kv_row_import_footprint] forecast before
    /// reading. None leaves admission to the allocator and receiving store.
    pub fn read_kv_rows_with_limit(
        &self,
        h: KvHistory,
        allocator: &HostTensorAllocator,
        reader: &mut dyn Read,
        bound: Option<HostTransferFootprint>,
    ) -> Result<StateValue> {
        let (owner, offer) = self.exact_receiver(h)?;
        owner.check_row_cost(h, offer, bound)?;
        let bytes = kv_export_bytes(h)? as u64;
        // Do not prefetch any following fields or the enclosing checksum.
        let mut rows = std::io::BufReader::new(reader.take(bytes));
        let source = Source::Rows(&mut rows);
        let child = match (&owner.0.store, offer) {
            (Some(store), KvImport::Direct) => {
                store.import_direct(KvDirect { history: h, source })?
            }
            (Some(store), KvImport::Blocks(rows)) if h.length != 0 => {
                store.import_blocks(KvBlocks {
                    rows,
                    history: h,
                    source,
                    allocator,
                })?
            }
            _ => {
                let pair = KvExport::read_pair(source, h, allocator)?;
                // Unlike the streaming receivers, ordinary pair import can
                // also be lossy. Recheck after the caller's last read.
                owner.check_exact_import(h)?;
                // The complete pair is already live. A new direct or block
                // offer cannot discount its scratch while importing it.
                owner.check_row_cost(h, KvImport::Pair, bound)?;
                return owner.create(h, pair);
            }
        };
        if !rows.buffer().is_empty() || rows.get_ref().limit() != 0 {
            return Err(rejected(format!(
                "store accepted incomplete KV data for {h:?}, require the importer to consume all {bytes} bytes"
            )));
        }
        Ok(owner.imported(h, child))
    }
}

impl StateValue {
    /// Stream visible rows only, in row/batch/head order with each head's K
    /// then V in little-endian FP32. Buffer the writer for small rows. Dense
    /// fields are borrowed. Range-capable stores reuse a bounded Host pair.
    /// Other exact stores must export the entire pair. No source loan spans I/O.
    pub fn write_kv_rows(
        &self,
        allocator: &HostTensorAllocator,
        writer: &mut dyn Write,
    ) -> Result<()> {
        self.check_exact_export()?;
        let kv = self.kv()?;
        let h = kv.history;
        if kv_export_bytes(h)? == 0 {
            return Ok(());
        }
        let mut row = 0;
        let mut write = |block: KvHistory, fields: [&Tensor; 2]| {
            let pair = [
                fields[0].try_as_host_bytes()?,
                fields[1].try_as_host_bytes()?,
            ];
            for t in 0..block.length {
                for lane in 0..block.batch * block.heads {
                    let index = lane * block.length + t;
                    for (field, width) in pair.into_iter().zip([block.key_width, block.value_width])
                    {
                        let bytes = width * size_of::<f32>();
                        writer
                            .write_all(&field[index * bytes..][..bytes])
                            .map_err(|source| crate::SessionError::KvRowIo {
                                operation: "write",
                                row,
                                source,
                            })?;
                    }
                }
                row += 1;
            }
            Ok(())
        };
        match &kv.backing {
            Backing::Dense(pair) => write(h, [&pair[0], &pair[1]]),
            Backing::Stored { value, .. } => {
                // The block is a local scratch choice, never a wire constraint.
                let rows = if value.supports_range_export() {
                    const TARGET_BYTES: usize = 64 * 1024;
                    let row_bytes = kv_export_bytes(KvHistory { length: 1, ..h })?;
                    (TARGET_BYTES / row_bytes).max(1)
                } else {
                    h.length
                };
                KvBlocks {
                    rows: NonZeroUsize::new(rows).expect("nonempty history"),
                    history: h,
                    source: Source::Pin(value.as_ref()),
                    allocator,
                }
                .visit_staged(|block, [key, val]| write(block, [key.tensor(), val.tensor()]))
            }
        }
    }
}
