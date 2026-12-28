//! A turn may write beyond a committed view, never through it.
//! The only publication is the owner's ordinary history replacement.
use super::*;
use std::borrow::Cow;
use std::cell::{OnceCell, RefCell};
use std::rc::{Rc, Weak};

/// A workflow may observe the original prompt on a later iteration. While
/// parked, its immutable prefix follows the cursor's verified publication.
#[derive(Default)]
pub(crate) struct PromptReader(Weak<RefCell<TokenIds>>);

impl PromptReader {
    pub(crate) fn release(&self) {
        if let Some(pin) = self.0.upgrade() {
            drop(pin.take());
        }
    }

    pub(crate) fn resume(&self, prefix: &TokenIds) {
        if let Some(pin) = self.0.upgrade() {
            pin.replace(prefix.clone());
        }
    }
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static STREAM_HISTORY_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static HISTORY_WRITES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn record_writes(count: usize) {
    HISTORY_WRITES.set(HISTORY_WRITES.get() + count);
}

enum PromptView {
    Tail(TokenIds),
    Private(PendingTokenIds),
}

impl std::ops::Deref for PromptView {
    type Target = TokenIds;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Tail(view) => view,
            Self::Private(pending) => pending,
        }
    }
}

pub(crate) struct HistoryPrompt<'a> {
    base: TokenIds,
    supplied: Cow<'a, [TokenId]>,
    view: PromptView,
    reader: OnceCell<Rc<RefCell<TokenIds>>>,
    limit: Option<usize>,
}

impl<'a> HistoryPrompt<'a> {
    /// Prefer a geometrically grown allocation. Slack is optional and charged
    /// to the same authority. A tight grant can admit just the requested rows.
    pub(crate) fn copy(
        scope: &ProcessorAllocationScope,
        parts: &[&[TokenId]],
        limit: Option<usize>,
    ) -> anyhow::Result<TokenIds> {
        use nxrt_memory_api::MemoryError;
        let len = parts
            .iter()
            .try_fold(0usize, |len, part| len.checked_add(part.len()))
            .context("Native history length overflow, shorten the session or response")?;
        let capacity = len
            .saturating_add(1)
            .checked_next_power_of_two()
            .unwrap_or(len)
            .min(limit.unwrap_or(usize::MAX))
            .max(len);
        let allocate = |n| scope.allocate::<TokenId>(n, ProcessorAllocationRole::History);
        let data = match allocate(capacity) {
            Err(error) if capacity > len && matches!(
                error.downcast_ref::<MemoryError>(),
                Some(MemoryError::TierExhausted { .. }
                    | MemoryError::CapacityUnavailable { .. }
                    | MemoryError::BackingAllocationRefused { .. })
            ) => allocate(len),
            result => result,
        }.context("admit Native logical history with its previous owner live, release retained snapshots or increase Host headroom")?;
        let mut pending = crate::processor_memory::PendingProcessorArray::new(data);
        let mut offset = 0;
        for part in parts {
            pending.as_mut_slice()[offset..offset + part.len()].copy_from_slice(part);
            offset += part.len();
        }
        #[cfg(test)]
        record_writes(len);
        let mut tokens = TokenIds::from_owned_array(pending.publish());
        tokens.truncate(len);
        Ok(tokens)
    }

    /// Only the live owner or the sole private candidate can grant a write.
    /// The allocator, role and original contiguous origin must also match.
    fn extend(
        owner: &mut TokenIds,
        scope: &ProcessorAllocationScope,
        offset: usize,
        rows: &[TokenId],
    ) -> Option<TokenIds> {
        if owner.0.start != 0 || offset < owner.len() {
            return None;
        }
        let end = offset.checked_add(rows.len())?;
        let array = Arc::get_mut(owner.0.data.as_mut()?)?.array_mut()?;
        array
            .history_storage_mut(scope)?
            .get_mut(offset..end)?
            .copy_from_slice(rows);
        #[cfg(test)]
        record_writes(rows.len());
        let mut view = owner.clone();
        view.0.length = end;
        Some(view)
    }

    /// The published history is immutable through the previous quantum.
    /// Only the newly selected suffix may extend its visible end.
    pub(crate) fn continue_stream(
        owner: &mut TokenIds,
        scope: &ProcessorAllocationScope,
        selected: &[TokenId],
        limit: usize,
    ) -> anyhow::Result<TokenIds> {
        if let Some(view) = Self::extend(owner, scope, owner.len(), selected) {
            return Ok(view);
        }
        Self::copy(scope, &[owner, selected], Some(limit))
    }

    pub(crate) fn stage(
        owner: &mut TokenIds,
        scope: &ProcessorAllocationScope,
        supplied: impl Into<Cow<'a, [TokenId]>>,
        limit: Option<usize>,
    ) -> anyhow::Result<Self> {
        let supplied = supplied.into();
        let view = match Self::extend(owner, scope, owner.len(), &supplied) {
            Some(view) => PromptView::Tail(view),
            None => PromptView::Private(PendingTokenIds::new(Self::copy(
                scope,
                &[owner, &supplied],
                limit,
            )?)),
        };
        Ok(Self {
            base: owner.clone(),
            supplied,
            view,
            reader: OnceCell::new(),
            limit,
        })
    }

    pub(crate) fn tokens(&self) -> &[TokenId] {
        &self.view
    }

    /// Only the reader can rebind the view. A consumer gets read access
    /// to the exact prompt, without access to the mutable pin or its tail.
    pub(crate) fn defer<T, F: FnOnce(&[TokenId]) -> T>(
        &self,
        read: F,
    ) -> impl FnOnce() -> T + use<T, F> {
        let pin = Rc::clone(
            self.reader
                .get_or_init(|| Rc::new(RefCell::new((*self.view).clone()))),
        );
        move || read(&pin.borrow())
    }

    pub(crate) fn reader(&self) -> PromptReader {
        PromptReader(self.reader.get().map(Rc::downgrade).unwrap_or_default())
    }

    /// Complete the candidate after sampling. The prompt may still share its
    /// allocation with the shorter committed view. Drop that temporary alias
    /// before checking exclusivity again. A later pin forces a private copy.
    pub(crate) fn finish(
        self,
        owner: &mut TokenIds,
        scope: &ProcessorAllocationScope,
        generated: &[TokenId],
    ) -> anyhow::Result<TokenIds> {
        Ok(self.finish_with_input(owner, scope, generated)?.0)
    }

    // Streaming also verifies the candidate against the independent delta.
    pub(crate) fn finish_with_input(
        self,
        owner: &mut TokenIds,
        scope: &ProcessorAllocationScope,
        generated: &[TokenId],
    ) -> anyhow::Result<(TokenIds, Cow<'a, [TokenId]>)> {
        let Self {
            base,
            supplied,
            view,
            reader,
            limit,
        } = self;
        drop(reader);
        anyhow::ensure!(
            base.shares_backing(owner)
                && base.0.start == owner.0.start
                && base.len() == owner.len(),
            "Native append lost its original logical history, discard this turn and reconcile the full prompt"
        );
        drop(base);
        let len = view.len();
        match view {
            PromptView::Tail(alias) => {
                drop(alias);
                if let Some(complete) = Self::extend(owner, scope, len, generated) {
                    return Ok((complete, supplied));
                }
            }
            PromptView::Private(pending) => {
                let mut candidate = pending.publish();
                if let Some(complete) = Self::extend(&mut candidate, scope, len, generated) {
                    return Ok((complete, supplied));
                }
                // Retire temporary storage before asking for a larger result.
                // Only the committed owner and its replacement need to fit.
                candidate.require_backing_release();
                drop(candidate);
            }
        }
        Ok((
            Self::copy(scope, &[owner, &supplied, generated], limit)?,
            supplied,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded(scope: &ProcessorAllocationScope) -> anyhow::Result<TokenIds> {
        HistoryPrompt::copy(scope, &[&[1, 2, 3, 4]], None)
    }

    #[test]
    fn unpublished_writes_never_extend_the_committed_view() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(32);
        let mut owner = seeded(&scope)?;
        let pending = HistoryPrompt::stage(&mut owner, &scope, &[7, 8], None)?;
        assert!(pending.view.shares_backing(&owner));
        assert!(owner.is_prefix_of(pending.tokens()));
        assert!(!pending.view.is_prefix_of(&owner));
        assert_eq!(&*owner, [1, 2, 3, 4]);
        let cancelled = pending.finish(&mut owner, &scope, &[9])?;
        assert_eq!(&*cancelled, [1, 2, 3, 4, 7, 8, 9]);
        drop(cancelled);
        assert_eq!(&*owner, [1, 2, 3, 4]);
        let retry = HistoryPrompt::stage(&mut owner, &scope, &[5], None)?;
        let complete = retry.finish(&mut owner, &scope, &[6])?;
        assert!(complete.shares_backing(&owner));
        assert_eq!(&*complete, [1, 2, 3, 4, 5, 6]);
        assert_eq!(&*owner, [1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn streamed_batch_preserves_pins_and_dropped_candidates() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(64);
        let mut owner = seeded(&scope)?;
        let stage = |owner: &mut TokenIds, output: &[TokenId]| {
            HistoryPrompt::continue_stream(owner, &scope, &output[2..], 8)
        };
        let pin = owner.clone();
        let private = stage(&mut owner, &[3, 4, 5, 6])?;
        assert!(!private.shares_backing(&pin));
        assert_eq!(&*private, [1, 2, 3, 4, 5, 6]);
        assert_eq!(&*pin, [1, 2, 3, 4]);
        drop((pin, private));

        let abandoned = stage(&mut owner, &[3, 4, 7, 8])?;
        assert!(abandoned.shares_backing(&owner));
        drop(abandoned);
        assert_eq!(&*owner, [1, 2, 3, 4]);
        let retry = stage(&mut owner, &[3, 4, 9])?;
        assert!(retry.shares_backing(&owner));
        assert_eq!(&*retry, [1, 2, 3, 4, 9]);
        assert_eq!(&*owner, [1, 2, 3, 4]);
        Ok(())
    }

    #[test]
    fn early_and_late_pins_force_private_writes() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(64);
        for early in [true, false] {
            let mut owner = seeded(&scope)?;
            let pin = early.then(|| owner.clone());
            let staged = HistoryPrompt::stage(&mut owner, &scope, &[7], Some(6))?;
            assert_eq!(staged.view.shares_backing(&owner), !early);
            let pin = pin.unwrap_or_else(|| owner.clone());
            let complete = staged.finish(&mut owner, &scope, &[8])?;
            assert!(!complete.shares_backing(&owner));
            assert_eq!(complete.retained_capacity_bytes(), 24);
            assert_eq!(&*complete, [1, 2, 3, 4, 7, 8]);
            assert_eq!(&*pin, [1, 2, 3, 4]);
        }
        Ok(())
    }

    #[test]
    fn exact_fit_retires_the_intermediate_before_growing_again() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(32);
        let role = ProcessorAllocationRole::History;
        let mut owner = TokenIds::copy_from(scope.clone(), &[1, 2, 3], role)?;
        let past = owner.clone();
        // 12 B committed + 16 B staged fit. 12 B committed + 20 B final
        // also fit, but retaining all three or any rounding would fail.
        let pending = HistoryPrompt::stage(&mut owner, &scope, &[4], None)?;
        assert_eq!(pending.view.retained_capacity_bytes(), 16);
        let refusal = pending.finish(&mut owner, &scope, &[5, 6]).unwrap_err();
        assert!(refusal.is::<nxrt_memory_api::MemoryError>(), "{refusal:#}");
        let retry = HistoryPrompt::stage(&mut owner, &scope, &[4], None)?;
        let complete = retry.finish(&mut owner, &scope, &[5])?;
        assert_eq!(complete.retained_capacity_bytes(), 20);
        assert_eq!(&*complete, [1, 2, 3, 4, 5]);
        assert_eq!(&*past, [1, 2, 3]);
        drop((complete, past, owner));
        assert_eq!(scope.allocate::<u8>(32, role)?.len(), 32);
        Ok(())
    }

    #[test]
    fn shifted_views_foreign_scopes_and_stale_owners_cannot_grant_a_tail() -> anyhow::Result<()> {
        let local = ProcessorAllocationScope::standalone(96);
        let other = ProcessorAllocationScope::standalone(32);
        let mut shifted = seeded(&local)?.slice(1..4)?;
        let detached = HistoryPrompt::stage(&mut shifted, &local, &[8], None)?;
        assert!(!detached.view.shares_backing(&shifted));
        let mut owner = seeded(&local)?;
        let error = detached.finish(&mut owner, &local, &[9]).unwrap_err();
        assert!(error.to_string().contains("original logical history"));
        let foreign = HistoryPrompt::stage(&mut owner, &other, &[7], None)?;
        assert!(!foreign.view.shares_backing(&owner));
        let complete = foreign.finish(&mut owner, &other, &[8])?;
        assert_eq!(&*complete, [1, 2, 3, 4, 7, 8]);
        assert_eq!(&*owner, [1, 2, 3, 4]);
        Ok(())
    }
}
