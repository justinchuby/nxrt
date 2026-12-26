//! The ONNX grid is a tensor expression. The plan only binds its compact
//! source, with a per-lane start or a per-row physical address.
use super::*;

#[derive(Debug)]
pub(super) struct IndexPort {
    pub(super) name: String,
    batch: Dim,
    rows: Option<Dim>,
}

impl IndexPort {
    pub(super) fn new(g: &Graph, id: ValueId, write: KvWrite) -> Result<Self, String> {
        let v = g
            .try_value(id)
            .ok_or_else(|| error(format!("unknown KVUpdate indices {id:?}")))?;
        let (batch, rows) = match (write, v.tensor_shape().map(Vec::as_slice)) {
            (KvWrite::Indexed { .. }, Some([batch])) => (*batch, None),
            (KvWrite::Positions { .. }, Some([batch, rows])) => (*batch, Some(*rows)),
            _ => {
                return Err(error(format!(
                    "KVUpdate {write:?} indices {id:?} require Int64 [B] for starts or [B,T] for positions"
                )));
            }
        };
        if !v.is_graph_input()
            || v.producer().is_some()
            || g.is_initializer(id)
            || v.tensor_dtype() != Some(DataType::Int64)
        {
            return Err(error(format!(
                "KVUpdate indices {id:?} must be an Int64 graph input without an initializer"
            )));
        }
        let name = v
            .name
            .clone()
            .ok_or_else(|| error(format!("unnamed KVUpdate indices {id:?}")))?;
        Ok(Self { name, batch, rows })
    }

    pub(super) fn check_shape(
        &self,
        batch: Option<usize>,
        rows: Option<usize>,
        symbols: &mut HashMap<crate::SymbolId, usize>,
    ) -> Result<(), String> {
        for (axis, dim, actual) in [
            ("batch", Some(self.batch), batch),
            ("rows", self.rows, rows),
        ] {
            let (Some(dim), Some(extent)) = (dim, actual) else {
                continue;
            };
            let declared = match dim {
                Dim::Static(n) => n,
                Dim::Symbolic(s) => *symbols.entry(s).or_insert(extent),
            };
            if extent != declared {
                return Err(error(format!(
                    "KVUpdate {:?} declares {axis}={declared}, expected {extent}. Supply one start per lane or one position per update row",
                    self.name
                )));
            }
        }
        Ok(())
    }

    pub(super) fn bind(
        &self,
        feed: Option<Binding<'_>>,
        write: KvWrite,
        batch: usize,
        rows: usize,
        capacity: usize,
    ) -> Result<(), String> {
        let name = &self.name;
        let shape = [batch, rows];
        let expected = if self.rows.is_some() {
            &shape[..]
        } else {
            &shape[..1]
        };
        let bytes = feed
            .filter(|v| v.dtype == DataType::Int64 && v.shape == expected)
            .and_then(|v| v.data)
            .filter(|data| {
                expected.iter().try_fold(8usize, |n, &d| n.checked_mul(d)) == Some(data.len())
            })
            .ok_or_else(|| {
                error(format!(
                    "KVUpdate requires readable Int64 {expected:?} indices in {name:?}"
                ))
            })?;
        let words = bytes.as_chunks::<8>().0;
        let KvWrite::Indexed { mode, .. } = write else {
            return check_positions(name, words, rows, capacity as i64);
        };
        // Row count was checked against the bound. Compare to the last legal
        // start so even INT64_MAX plus a multi-row chunk cannot overflow.
        for (lane, &word) in words.iter().enumerate() {
            let offset = i64::from_ne_bytes(word);
            if offset < 0 || (mode == IndexedMode::Linear && offset > (capacity - rows) as i64) {
                return Err(error(format!(
                    "KVUpdate {name:?} lane {lane} offset {offset} cannot write {rows} rows in {} mode at capacity {capacity}, use nonnegative offsets and keep linear writes in bounds",
                    mode.as_str()
                )));
            }
        }
        Ok(())
    }
}

fn check_positions(
    name: &str,
    words: &[[u8; 8]],
    rows: usize,
    capacity: i64,
) -> Result<(), String> {
    // A lane owns independent slots. Bound the duplicate check by T,
    // independent of the bank capacity or the number of heads.
    let mut seen = (rows > 1).then(HashSet::new);
    for (lane, indices) in words.chunks_exact(rows).enumerate() {
        if let Some(slots) = &mut seen {
            slots.clear();
        }
        for (row, &word) in indices.iter().enumerate() {
            let index = i64::from_ne_bytes(word);
            if !(-capacity..capacity).contains(&index) {
                return Err(error(format!(
                    "KVUpdate {name:?} lane {lane} row {row} position {index} outside [{}, {capacity}), supply in-bounds physical slots",
                    -capacity
                )));
            }
            let slot = if index < 0 { index + capacity } else { index };
            if seen.as_mut().is_some_and(|slots| !slots.insert(slot)) {
                return Err(error(format!(
                    "KVUpdate {name:?} lane {lane} row {row} repeats slot {slot}, assign distinct positions within each lane"
                )));
            }
        }
    }
    Ok(())
}
