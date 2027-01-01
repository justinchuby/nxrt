use super::*;

#[test]
fn run_scratch_does_not_pin_a_pathological_input_capacity() {
    with_run_scratch(|scratch| {
        scratch.inputs.reserve(SCRATCH_MAX_CAPACITY + 1);
        scratch.inputs.push(dummy_owned_input());
    });

    RUN_SCRATCH.with(|cell| {
        let cap = cell.borrow().inputs.capacity();
        assert!(
            cap <= SCRATCH_MAX_CAPACITY,
            "oversized scratch was parked: {cap}"
        );
    });
}

#[test]
fn run_scratch_does_not_pin_a_pathological_output_capacity() {
    let over = SCRATCH_MAX_CAPACITY + 1;
    with_run_scratch(|scratch| {
        scratch.owned.reserve(over);
        scratch.slots.reserve(over);
        assert!(scratch.owned.capacity() >= over);
        scratch.owned.push(dummy_owned_output());
        scratch.slots.push(SlotKind::Ort);
    });

    RUN_SCRATCH.with(|cell| {
        let slot = cell.borrow();
        assert!(
            slot.owned.capacity() <= SCRATCH_MAX_CAPACITY
                && slot.slots.capacity() <= SCRATCH_MAX_CAPACITY,
            "oversized scratch was parked: {} / {}",
            slot.owned.capacity(),
            slot.slots.capacity()
        );
    });
}

/// Bundling the storage must not bundle the keep/drop policy. Before these
/// three vectors shared a cell they were judged separately, and a node with
/// a pathological input arity did not cost the *output* vectors the
/// capacity they had earned.
///
/// Falsifier: replace the two independent bounds in
/// [`RunScratch::clear_and_bound`] with a single condition over all three
/// vectors and this fails both ways.
#[test]
fn run_scratch_bounds_each_vector_independently() {
    // Oversized inputs, ordinary outputs: the outputs must survive.
    RUN_SCRATCH.with(|cell| *cell.borrow_mut() = RunScratch::default());
    let kept = with_run_scratch(|scratch| {
        scratch.inputs.reserve(SCRATCH_MAX_CAPACITY + 1);
        scratch.owned.reserve(SCRATCH_MAX_CAPACITY);
        scratch.slots.reserve(SCRATCH_MAX_CAPACITY);
        scratch.owned.capacity()
    });
    RUN_SCRATCH.with(|cell| {
        let slot = cell.borrow();
        assert!(
            slot.inputs.capacity() <= SCRATCH_MAX_CAPACITY,
            "pathological input capacity was parked: {}",
            slot.inputs.capacity()
        );
        assert!(
            slot.owned.capacity() >= kept,
            "an oversized input vector cost the outputs their capacity: {} vs {kept}",
            slot.owned.capacity()
        );
    });

    // And the converse: oversized outputs must not cost the inputs theirs.
    RUN_SCRATCH.with(|cell| *cell.borrow_mut() = RunScratch::default());
    let kept_in = with_run_scratch(|scratch| {
        scratch.inputs.reserve(SCRATCH_MAX_CAPACITY);
        scratch.owned.reserve(SCRATCH_MAX_CAPACITY + 1);
        scratch.slots.reserve(SCRATCH_MAX_CAPACITY + 1);
        scratch.inputs.capacity()
    });
    RUN_SCRATCH.with(|cell| {
        let slot = cell.borrow();
        assert!(
            slot.owned.capacity() <= SCRATCH_MAX_CAPACITY,
            "pathological output capacity was parked: {}",
            slot.owned.capacity()
        );
        assert!(
            slot.inputs.capacity() >= kept_in,
            "an oversized output vector cost the inputs their capacity: {} vs {kept_in}",
            slot.inputs.capacity()
        );
    });
}

/// A kernel that re-enters `Compute` on this thread finds the cell
/// borrowed. That must degrade to a fresh allocation, not panic.
///
/// Falsifier: use `borrow_mut` instead of `try_borrow_mut` in
/// [`with_run_scratch`] and this panics.
#[test]
fn run_scratch_is_reentrancy_safe() {
    RUN_SCRATCH.with(|cell| {
        let _held = cell.borrow_mut();
        with_run_scratch(|scratch| {
            scratch.inputs.push(dummy_owned_input());
            scratch.owned.push(dummy_owned_output());
            scratch.slots.push(SlotKind::Ort);
            assert_eq!(scratch.inputs.len(), 1);
            assert_eq!(scratch.owned.len(), 1);
        });
    });
}

/// A nested `Run` must not be handed storage the outer call is still using,
/// and must not disturb it. The outer call borrows the cell for its whole
/// duration, so the inner one falls back to storage of its own.
///
/// Falsifier: hand the inner call the same `&mut RunScratch` and the inner
/// emptiness assertion fails; clear the cell on acquire instead of on exit
/// and the outer call loses its inputs.
#[test]
fn a_nested_run_does_not_alias_the_outer_runs_scratch() {
    with_run_scratch(|outer| {
        outer.inputs.push(dummy_owned_input());
        outer.owned.push(dummy_owned_output());
        outer.slots.push(SlotKind::Ort);

        with_run_scratch(|inner| {
            assert!(
                inner.inputs.is_empty() && inner.owned.is_empty() && inner.slots.is_empty(),
                "a nested Run was handed the outer Run's live bookkeeping: \
                     {} inputs / {} outputs / {} slots",
                inner.inputs.len(),
                inner.owned.len(),
                inner.slots.len()
            );
            inner.inputs.push(dummy_owned_input());
        });

        assert_eq!(
            (outer.inputs.len(), outer.owned.len(), outer.slots.len()),
            (1, 1, 1),
            "a nested Run disturbed the outer Run's bookkeeping"
        );
    });
}

/// Thread-local, so two threads never share a buffer -- concurrent `Run`s
/// on different threads cannot alias each other's bookkeeping.
#[test]
fn run_scratch_is_per_thread() {
    // Park a capacity a fresh `Vec` would not land on by itself: an empty
    // `Vec::reserve(1)` already gives 4 for these element sizes, so a
    // smaller parked capacity could not tell reuse from a coincidence.
    let parked = with_run_scratch(|scratch| {
        for _ in 0..SCRATCH_MAX_CAPACITY {
            scratch.owned.push(dummy_owned_output());
            scratch.slots.push(SlotKind::Ort);
        }
        scratch.owned.capacity()
    });
    assert!(parked >= SCRATCH_MAX_CAPACITY);

    let other = std::thread::spawn(|| {
        with_run_scratch(|scratch| {
            scratch.owned.reserve(1);
            scratch.owned.capacity()
        })
    })
    .join()
    .unwrap();
    assert!(
        other < parked,
        "a fresh thread reused another thread's capacity: {other} vs {parked}"
    );
}

/// Many threads borrowing and returning concurrently must not observe each
/// other's storage, and must not panic on teardown.
#[test]
fn concurrent_runs_do_not_share_scratch() {
    let threads: Vec<_> = (0..8)
        .map(|t| {
            std::thread::spawn(move || {
                for _ in 0..200 {
                    with_run_scratch(|scratch| {
                        for _ in 0..=(t % 4) {
                            scratch.inputs.push(dummy_owned_input());
                            scratch.owned.push(dummy_owned_output());
                            scratch.slots.push(SlotKind::Ort);
                        }
                        assert_eq!(scratch.inputs.len(), (t % 4) + 1);
                    });
                }
            })
        })
        .collect();
    for t in threads {
        t.join().expect("no thread panicked");
    }
}

/// A panic inside the `Run` must not park a dirty buffer. The scratch is
/// borrowed rather than moved out, so this is the guard's `Drop` running
/// during the unwind -- not a side effect of dropping an owned value.
///
/// This is the **only** test that can tell `ScratchGuard::drop` from a call
/// at the end of `with_run_scratch`'s success path, because unwinding is
/// the only exit where the two differ. An earlier version of this suite
/// also claimed an "early return" test pinned that distinction; it did not,
/// and could not -- a `return` out of an `FnOnce` *is* the success path.
/// Review caught the false claim. Do not delete this test in favour of one
/// that looks like it covers the same ground.
///
/// Falsifier: clear the scratch at the end of `with_run_scratch` instead of
/// in `ScratchGuard::drop` and the next borrow finds a live `OwnedInput`.
#[test]
fn a_panic_inside_the_run_parks_nothing_dirty() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let caught = std::panic::catch_unwind(|| {
        with_run_scratch(|scratch| {
            scratch.inputs.push(dummy_owned_input());
            scratch.owned.push(dummy_owned_output());
            panic!("kernel exploded");
        })
    });
    std::panic::set_hook(hook);
    assert!(caught.is_err(), "the test panic must actually have fired");

    with_run_scratch(|scratch| {
        assert!(
            scratch.inputs.is_empty() && scratch.owned.is_empty(),
            "a panicking Run parked {} live inputs / {} live outputs",
            scratch.inputs.len(),
            scratch.owned.len()
        );
    });
}

/// Every pool operation must go through the `Run`'s own pool.
///
/// An independent review of the change that moved this pool into
/// `RunScratch` found a mutation that survived the entire suite: redirect
/// the single `take` call site to a throwaway pool. Every buffer is then
/// freshly allocated on every node -- the exact cost the move existed to
/// remove -- while the seven `recycle` sites keep filling the real pool,
/// which is now read by nobody. It is correctness preserving, so no
/// behavioural test can see it, and the unit tests below cannot either
/// because they own their pools and never touch these call sites.
///
/// A newtype makes the accidental form (`&mut Vec::new()`) fail to compile.
/// This pins the deliberate one: **no pool operation anywhere in this file
/// is performed on a pool other than the one destructured from
/// `RunScratch`.** Stated as a ratio rather than as fixed call counts, so
/// that adding or removing a legitimate call site does not trip it.
#[test]
fn every_pool_operation_goes_through_the_run_scratch_pool() {
    let prod = production_source(COMPUTE_SOURCES);
    let prod = prod.as_str();

    for method in ["take_intermediate", "recycle_storage"] {
        let calls = prod.matches(&format!(".{method}(")).count();
        let via_pool = prod.matches(&format!("host_pool.{method}(")).count();

        // Anti-vacuity, and the reason it is not optional: if either method
        // is renamed, both counts fall to zero and the equality below holds
        // trivially. The guard has to be unconditional -- a check that
        // itself skips when the thing it guards disappears is the failure
        // it exists to prevent.
        assert!(
            calls > 0,
            "no calls to `{method}` found; this test would pass vacuously"
        );
        assert_eq!(
            calls,
            via_pool,
            "{} call(s) to `{method}` do not use the `RunScratch` pool; a \
                 pool built at the call site allocates on every node and no \
                 behavioural test can see it",
            calls - via_pool
        );
    }
    // The storage classifier delegates writable vectors to this same pool.
    // No other production caller may bypass classification or construct a
    // throwaway pool for this lower-level vector helper.
    let classifier = prod
        .split_once("fn recycle_storage(")
        .unwrap()
        .1
        .split_once("\n    }\n")
        .unwrap()
        .0;
    let delegated = classifier.matches("self.recycle_intermediate(").count();
    assert!(
        delegated > 0,
        "storage classification must recycle writable vectors"
    );
    assert_eq!(
        prod.matches(".recycle_intermediate(").count(),
        delegated,
        "vector recycling must occur only inside HostPool's storage classifier"
    );
}

/// The `Run` path must resolve the thread-local exactly **once**. Taking
/// the scratch out and putting it back cost two resolutions; borrowing it
/// costs one. That is not observable from a unit test, so it is asserted
/// structurally.
///
/// Falsifier: reintroduce a second scratch thread-local, or add another
/// `RUN_SCRATCH.with` on the `Run` path, and this fails.
#[test]
fn a_run_resolves_the_scratch_thread_local_exactly_once() {
    let prod = production_source(COMPUTE_SOURCES);
    let prod = prod.as_str();

    // Anchor: the thing being counted must exist, or the count is vacuous.
    assert!(
        prod.contains("static RUN_SCRATCH:"),
        "RUN_SCRATCH is gone -- this test would pass vacuously"
    );

    // Counting resolutions of one *name* is not enough: splitting the pool
    // back apart introduces a differently-named thread-local and leaves the
    // RUN_SCRATCH count untouched. So the property asserted is the total
    // thread-local surface of this module -- every declaration and every
    // resolution of any of them.
    let mut declared: Vec<&str> = prod
        .match_indices("\n    static ")
        .chain(prod.match_indices("\n    pub(super) static "))
        .map(|(i, m)| {
            let rest = &prod[i + m.len()..];
            &rest[..rest.find(':').unwrap_or(0)]
        })
        .collect();
    declared.sort_unstable();
    assert_eq!(
        declared,
        ["ENABLED", "ENABLED", "RUN_SCRATCH"],
        "the set of thread-locals in compute.rs changed; a new per-`Run` \
             pool costs another __tls_get_addr on the hot path"
    );
    // Other objects (for example the cold provider handle) may also have
    // a `with` method. Count resolutions of every declared TLS name; the
    // declaration assertion above still rejects a second scratch pool.
    declared.dedup();
    let resolutions: usize = declared
        .iter()
        .map(|name| {
            prod.matches(&format!("{name}.with(")).count()
                + prod.matches(&format!("{name}.try_with(")).count()
        })
        .sum();
    assert_eq!(
        resolutions, 1,
        "the number of thread-local resolutions in compute.rs changed"
    );

    // Scoping this count to `compute_execute`'s body is not enough: a
    // helper defined outside it that acquires the scratch, called from
    // inside the per-node loop, regresses the optimisation while the body
    // contains neither name. Review found exactly that bypass. So the call
    // sites are counted over the whole production source instead -- there
    // must be exactly one in the crate, and it must be the one in
    // `compute_execute`.
    assert!(
        prod.contains("fn with_run_scratch<"),
        "with_run_scratch is gone -- this count would be vacuous"
    );
    // The definition is generic (`fn with_run_scratch<R>(`), so it does not
    // match `with_run_scratch(` -- but subtract it anyway, so that making
    // the signature non-generic does not silently turn the definition into
    // a phantom call site and mask a real second one.
    let acquisitions =
        prod.matches("with_run_scratch(").count() - prod.matches("fn with_run_scratch(").count();
    assert_eq!(
        acquisitions, 1,
        "the scratch is acquired somewhere other than the one place on the \
             `Run` path; a second site costs another __tls_get_addr"
    );

    let start = prod
        .find("unsafe extern \"C\" fn compute_execute(")
        .expect("compute_execute exists");
    let body = &prod[start..];
    let end = body.find("\n}\n").expect("compute_execute terminates") + 3;
    let body = &body[..end];
    assert_eq!(
        body.matches("with_run_scratch(").count(),
        1,
        "compute_execute acquires the scratch more than once per Run"
    );

    // The recycle must live in the guard's `Drop`, not in the `Run` body.
    // That is the whole reason an early `return` cannot skip it any more --
    // and it is a placement no behavioural unit test can observe except
    // through an unwind, so it is asserted here as well.
    let drop_impl = prod
        .split_once("impl Drop for ScratchGuard<'_> {")
        .expect("ScratchGuard has a Drop impl")
        .1;
    assert!(
        drop_impl[..drop_impl.find("\n}").unwrap_or(0)].contains("clear_and_bound()"),
        "ScratchGuard::drop no longer recycles; an early return or an \
             unwinding kernel would park a dirty buffer"
    );
    assert_eq!(
        body.matches("clear_and_bound(").count(),
        0,
        "compute_execute recycles the scratch itself; a call in the body is \
             a call every early `return` above it skips, which is exactly the \
             defect the guard removed"
    );
}
