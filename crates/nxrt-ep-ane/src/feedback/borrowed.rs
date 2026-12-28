//! A mapped request retains the source IOSurfaces and destination bank and
//! lane surfaces. Neither endpoint alone can authorize retaining them.
use super::Result;
use std::sync::{Arc, Mutex};

/// Exactly two endpoints. Replacing or dropping either one retires the
/// cached owner before the endpoint's grants are released. An in-flight
/// request has separate leases on the actual bank and lane.
pub(super) struct Endpoint<T>(Arc<Mutex<Option<T>>>);

impl<T> Drop for Endpoint<T> {
    fn drop(&mut self) {
        // Serialize teardown too. Neither owner may release its grants
        // while its peer is still unmapping the last cached request.
        let mut mapped = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *mapped = None;
    }
}

impl<T: Clone> Endpoint<T> {
    /// Remember one peer per source bank and one per destination program.
    /// Never retain a Bank Arc or Weak here. Both prevent pool reuse.
    pub(super) fn get(
        source: &Mutex<Option<Self>>,
        destination: &mut Option<Self>,
        create: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        #[cfg(test)]
        if super::funding_tests::FRESH.get() {
            return create();
        }
        let mut peer = source.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(a), Some(b)) = (&*peer, &*destination)
            && Arc::ptr_eq(&a.0, &b.0)
        {
            // Both endpoints are held. Neither can retire this value.
            return Ok(a
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .expect("both request owners live")
                .clone());
        }
        let program = create()?;
        let pair = Arc::new(Mutex::new(Some(program.clone())));
        let previous = peer.replace(Self(pair.clone()));
        drop(peer);
        // No source lock across driver teardown or execution.
        *destination = Some(Self(pair));
        drop(previous);
        Ok(program)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_teardown_retires_the_cache_before_either_owner_returns() -> Result<()> {
        for _ in 0..16 {
            let source = Mutex::default();
            let mut destination = None;
            let mapped = Endpoint::get(&source, &mut destination, || Ok(Arc::new(())))?;
            let witness = Arc::downgrade(&mapped);
            drop(mapped);
            let gate = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    gate.wait();
                    drop(source);
                    assert!(witness.upgrade().is_none());
                });
                gate.wait();
                drop(destination);
                assert!(witness.upgrade().is_none());
            });
        }
        Ok(())
    }

    #[test]
    fn reuse_requires_both_live_owners_and_never_reassigns_an_old_pair() -> Result<()> {
        let first = Mutex::default();
        let second = Mutex::default();
        let mut target = None;
        let create = || Ok(Arc::new(()));
        let value = Endpoint::get(&first, &mut target, create)?;
        let hit = Endpoint::get(&first, &mut target, || panic!("cache miss"))?;
        assert!(Arc::ptr_eq(&value, &hit));
        let pending = Arc::downgrade(&value);
        drop(value);
        assert!(
            Endpoint::get(&second, &mut target, || Err(crate::error("binding failed"))).is_err()
        );
        assert_eq!(pending.strong_count(), 2);
        let next = Endpoint::get(&second, &mut target, create)?;
        assert_eq!(pending.strong_count(), 1);
        drop(hit);
        assert!(pending.upgrade().is_none());
        drop(first);
        let mut sibling = None;
        let other = Endpoint::get(&second, &mut sibling, create)?;
        assert_eq!(Arc::strong_count(&next), 1);
        drop(target);
        assert_eq!(Arc::strong_count(&other), 2);
        drop(second);
        assert_eq!(Arc::strong_count(&other), 1);
        Ok(())
    }
}
