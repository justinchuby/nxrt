//! Pure fixed-bank writes are storage operations. Validation and the
//! logical transition still come from the original graph's KV plan.
use super::*;
use state::{KvReplacement, KvWrite};

pub(super) struct Readers {
    pub rows: Rows,
    pub wider: Wider,
}

/// A checked write into an immutable full bank. Borrowed data is valid
/// only for this call. No materialized index grids or history tensors.
pub struct RowReplacement<'a> {
    history: KvHistory,
    count: usize,
    updates: [&'a [f32]; 2],
    control: &'a [[u8; 8]],
    write: KvWrite,
}

impl<'a> RowReplacement<'a> {
    pub fn history(&self) -> KvHistory {
        self.history
    }

    pub fn row_count(&self) -> usize {
        self.count
    }

    /// K and V in [batch,heads,row_count,width] order with independent widths.
    pub fn updates(&self) -> [&'a [f32]; 2] {
        self.updates
    }

    /// Physical destinations in update order for one lane. The shared
    /// index guard already proved bounds and rejected signed aliases.
    pub fn slots(&self, lane: usize) -> Option<impl ExactSizeIterator<Item = usize> + '_> {
        if lane >= self.history.batch {
            return None;
        }
        let capacity = self.history.length;
        let index = |i: usize| i64::from_ne_bytes(self.control[i]);
        let start = match self.write {
            KvWrite::Indexed { .. } => Some((index(lane) as u64 % capacity as u64) as usize),
            KvWrite::Positions { .. } => None,
            KvWrite::Append => unreachable!("fixed replacements only"),
        };
        Some((0..self.count).map(move |i| match start {
            // Normalize even INT64_MAX before adding. A checked block
            // spans at most one revolution.
            Some(start) if i >= capacity - start => i - (capacity - start),
            Some(start) => start + i,
            None => {
                let slot = index(lane * self.count + i);
                if slot < 0 {
                    (slot + capacity as i64) as usize
                } else {
                    slot as usize
                }
            }
        }))
    }
}

pub(super) fn invoke(
    writes: &[KvReplacement],
    outputs: &[InvocationPort],
    feeds: &HashMap<&str, Option<&Tensor>>,
    states: HashMap<ValueId, &StateValue>,
    expected: &HashMap<ValueId, KvHistory>,
    selected: Option<&HashSet<ValueId>>,
    read: Option<(&mut Rows, NonZeroUsize)>,
) -> Result<InvocationOutputs> {
    let mut result = InvocationOutputs::default();
    let tensor = |name: &str| {
        feeds
            .get(name)
            .copied()
            .flatten()
            .ok_or_else(|| rejected(format!("missing KV replacement input {name:?}")))
    };
    let banks = || outputs.iter().filter(|p| p.lineage.is_some());
    debug_assert_eq!(writes.len(), banks().count());
    for (write, port) in writes.iter().zip(banks()) {
        debug_assert_eq!(write.next, port.id);
        if !write.observed && selected.is_some_and(|ids| !ids.contains(&write.next)) {
            continue;
        }
        let base = states[&write.past];
        let history = base.history()?;
        if expected.get(&write.next) != Some(&history) {
            return Err(rejected(
                "fixed KV write must preserve the complete bank geometry".into(),
            ));
        }
        let [key, value] = &write.step;
        let k = tensor(key)?;
        let v = tensor(value)?;
        let request = RowReplacement {
            history,
            count: k.shape[2],
            updates: [rows::fp32(key, k)?, rows::fp32(value, v)?],
            control: tensor(&write.control)?
                .try_as_host_bytes()?
                .as_chunks::<8>()
                .0,
            write: write.write,
        };
        result
            .states
            .insert(port.name.clone(), base.replace_rows(request)?);
    }
    if let Some((rows, count)) = read {
        // The same dispatch can read old and new versions. A context may
        // require a successor even if the caller will discard that bank.
        let mut versions = states;
        for (write, port) in writes.iter().zip(banks()) {
            if write.observed {
                versions.insert(write.next, &result.states[&port.name]);
            }
        }
        result.tensors = rows
            .invoke(outputs, feeds, &versions, expected, selected, count)?
            .tensors;
        if let Some(ids) = selected {
            for port in banks().filter(|p| !ids.contains(&p.id)) {
                result.states.remove(&port.name);
            }
        }
    }
    Ok(result)
}
