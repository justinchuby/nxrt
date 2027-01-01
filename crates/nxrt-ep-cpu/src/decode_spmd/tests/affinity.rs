use super::*;

/// `node_shards` must *consult* the explicit request, not merely have a
/// correct helper sitting next to it.
///
/// This is the anti-vacuity guard for #1792. Every other test here also
/// passes against the unfixed code, because the bug was never in the
/// helpers -- it was that the builder never called them. Deleting the early
/// return in `node_shards_with` fails this and only this.
#[test]
fn node_shards_consults_the_explicit_request_before_default_placement() {
    let sentinel = NodeShard {
        index: 7,
        cpus: vec![100, 101],
        workers: 2,
    };
    let shards = node_shards_with(
        16,
        0,
        |total| {
            assert_eq!(total, 16, "the worker count must reach the request");
            Some(vec![sentinel.clone()])
        },
        None,
    );
    assert_eq!(
        shards.len(),
        1,
        "an honored request must replace default placement outright"
    );
    assert_eq!(shards[0].cpus, sentinel.cpus);
    assert_eq!(shards[0].index, 7);
    assert_eq!(shards[0].workers, 2);
}

/// ...and with no request, placement is what it was before this change.
/// That is the regression that would matter most: routing everything
/// through the parser would silently unpin the default pool, because
/// `DecodeAffinity::parse(None)` is `Off`.
#[test]
fn no_explicit_request_leaves_default_placement_intact() {
    let allowed = crate::decode_affinity::allowed_cpus();
    let defaulted = node_shards_with(16, 0, |_| None, allowed.as_deref());
    // Whatever this host's topology, the default path never returns an
    // empty schedule or a pool with no workers.
    assert!(!defaulted.is_empty());
    assert!(defaulted.iter().map(|s| s.workers).sum::<usize>() > 0);
    // Deferring must reach the real placement policy, not the unpinned
    // single shard `off` produces: on any host with a known allowed set the
    // default path pins.
    if allowed.is_some_and(|cpus| !cpus.is_empty()) {
        assert!(
            defaulted.iter().any(|shard| !shard.cpus.is_empty()),
            "default placement pins when the allowed set is known"
        );
    }
}

/// On a one-CPU-per-core cpuset the core rule and the historical
/// logical-CPU rule agree at **every** width.
///
/// #1729 changed this reserve from `total < allowed ? total : allowed - 1`
/// to `min(total, cores - 1)` within the core budget. When the mask holds
/// one CPU per physical core, `allowed == cores` and the two coincide:
/// below saturation `min(total, allowed - 1) == total` because
/// `total <= allowed - 1`; at and above saturation both give `allowed - 1`.
///
/// That equality is what makes every `taskset`-pinned CPU matmul benchmark
/// comparable across #1729 --
/// the pool has the same number of workers on the same CPUs before and
/// after. It is asserted because it was very nearly got wrong the other
/// way: the post-#1729 formula is easy to read as a change at saturation,
/// and it is only *not* one because the pre-#1729 formula reserved there
/// too. A future change to the reserve that breaks this silently
/// invalidates a file full of measurements, so let it break here instead.
#[test]
fn the_core_reserve_matches_the_logical_reserve_on_a_one_cpu_per_core_mask() {
    // The rule #1729 replaced, kept here as the reference to compare
    // against rather than described in prose.
    fn logical_rule(total: usize, allowed_count: usize) -> usize {
        if allowed_count == 0 || total < allowed_count {
            return total;
        }
        allowed_count
            .saturating_sub(DISPATCHER_RESERVED_CPUS)
            .max(1)
    }

    for mask in [1usize, 2, 4, 8, 16, 32] {
        for total in 1..=(mask * 2) {
            assert_eq!(
                reserve_single_group_headroom(total, mask, mask),
                logical_rule(total, mask),
                "core and logical reserves disagree at total={total} on a \
                     {mask}-CPU one-per-core mask, so #1729 moved the worker \
                     count of a pinned benchmark"
            );
        }
    }

    // The contrast: with both SMT siblings allowed the rules genuinely
    // differ, which is the 16-workers-on-8-cores case #1729 exists to fix.
    // Without this the test above would also pass on a reserve that had
    // simply stopped distinguishing the two masks.
    assert_eq!(reserve_single_group_headroom(16, 32, 16), 15);
    assert_eq!(logical_rule(16, 32), 16);
}

#[test]
fn reserve_single_group_headroom_is_a_noop_when_headroom_exists_or_affinity_unknown() {
    // Requested workers < allowed CPUs: genuine headroom already exists, so
    // the count is unchanged (the numa-split / flat paths are untouched too).
    assert_eq!(reserve_single_group_headroom(16, 32, 0), 16);
    assert_eq!(reserve_single_group_headroom(31, 32, 0), 31);
    // allowed_count == 0 means the allowed set is unknown; workers run
    // unpinned and cannot occupy every core, so nothing is capped.
    assert_eq!(reserve_single_group_headroom(32, 0, 0), 32);
    assert_eq!(reserve_single_group_headroom(1, 0, 0), 1);
}

#[test]
fn reserve_split_headroom_reserves_one_cpu_per_node_only_when_fully_subscribed() {
    // Both nodes fully subscribed (workers == node CPUs): each is reduced by
    // one so every socket keeps a free core for the dispatcher, whichever
    // node it lands on. A node with existing headroom is left untouched.
    let mut shards = vec![
        NodeShard {
            index: 0,
            cpus: (0..16).collect(),
            workers: 16,
        },
        NodeShard {
            index: 1,
            cpus: (16..32).collect(),
            workers: 10,
        },
    ];
    reserve_split_headroom(&mut shards);
    assert_eq!(shards[0].workers, 15);
    assert_eq!(shards[1].workers, 10);
    // CPU lists are preserved; only the pinned-worker count shrinks, so the
    // reserved (highest-index) CPU of a capped node stays unpinned.
    assert_eq!(shards[0].cpus.len(), 16);
}

#[test]
fn reserve_split_headroom_floors_at_one_worker_per_node() {
    let mut shards = vec![NodeShard {
        index: 0,
        cpus: vec![7],
        workers: 1,
    }];
    reserve_split_headroom(&mut shards);
    assert_eq!(shards[0].workers, 1);
}

#[test]
fn node_row_lengths_split_proportionally_and_cover_all_rows() {
    let pool = two_group_pool();
    assert_eq!(pool.node_row_lengths(100).as_slice(), &[50, 50]);
    assert_eq!(pool.node_row_lengths(101).as_slice(), &[50, 51]);
    assert_eq!(pool.node_row_lengths(1).as_slice(), &[0, 1]);
    assert_eq!(pool.node_row_lengths(0).as_slice(), &[0, 0]);
}

#[test]
fn worker_row_segments_are_disjoint_and_cover_every_row() {
    let pool = two_group_pool();
    let n = 37usize;
    let segments = pool.worker_row_segments(n);
    assert_eq!(segments.len(), pool.total_workers());
    // Contiguous, non-overlapping, covering exactly 0..n.
    let mut expected_start = 0;
    for (start, len) in &segments {
        assert_eq!(*start, expected_start);
        expected_start += len;
    }
    assert_eq!(expected_start, n);
}

#[test]
fn worker_row_segments_aligned_snaps_interior_boundaries_and_covers_every_row() {
    // Every interior boundary must be a multiple of `align`; the segments
    // must still be contiguous, disjoint, and cover exactly 0..n. This is
    // the alignment invariant required by boundary-sensitive kernel tiles;
    // their numerical equivalence is checked by the relevant kernel tests.
    let pool = single_group_pool(3);
    for &align in &[4usize, 16] {
        for &n in &[97usize, 128, 151936, 1, 0, 5, 17] {
            let segments = pool.worker_row_segments_aligned(n, align);
            assert_eq!(segments.len(), pool.total_workers());
            let mut expected_start = 0;
            for (index, &(start, len)) in segments.iter().enumerate() {
                assert_eq!(start, expected_start, "n={n} align={align} seg {index}");
                // Interior boundaries (every start past the first) must be
                // align-aligned; the final segment may end at an unaligned n.
                assert_eq!(
                    start % align,
                    0,
                    "n={n} align={align}: segment start {start} not aligned"
                );
                expected_start += len;
            }
            assert_eq!(expected_start, n, "n={n} align={align}: must cover 0..n");
        }
    }
}

/// The env string must reach dispatch, and must change what dispatch does.
///
/// This is the assertion that #2014 taught: the `steal` schedule was covered
/// by tests that constructed `DecodeSchedule::Steal` directly, so the
/// implementation was verified while its *reachability* was not, and the
/// knob was inert in every shipped build for as long as it existed. A knob
/// is not verified until an observable changes when you turn it. So this
/// starts from the documented string, not from a `ChunkPermutation` value.
#[test]
#[cfg_attr(miri, ignore = "Miri cannot spawn the child process this needs")]
fn the_chunk_permutation_env_string_reaches_dispatch() {
    let (default_map, default_sum, default_label) = chunk_permutation_child_report(None);
    let (identity_map, identity_sum, identity_label) =
        chunk_permutation_child_report(Some("identity"));
    let (rotated_map, rotated_sum, rotated_label) =
        chunk_permutation_child_report(Some("rotate:3"));
    let (seeded_map, seeded_sum, seeded_label) = chunk_permutation_child_report(Some("seed:7"));

    // The label the pool reports about itself is the observable a benchmark
    // harness reads, so it has to agree with what was asked for -- otherwise
    // an arm that silently ran the default would look like a valid arm.
    assert_eq!(default_label, "identity", "unset must report `identity`");
    assert_eq!(identity_label, "identity");
    assert_eq!(
        rotated_label, "rotate:3",
        "the pool must report the rotation it built with"
    );
    assert_eq!(seeded_label, "seed:7");

    // Default is the identity, and `identity` spells the default.
    assert_eq!(
        default_map, identity_map,
        "unset must behave exactly as `identity`"
    );

    // The observable changed when the knob was turned: without this the test
    // would pass against a build where the env read was dead code.
    assert_ne!(
        identity_map, rotated_map,
        "`rotate:3` did not change the lane->chunk map, so the env string \
             never reached dispatch"
    );
    assert_ne!(
        identity_map, seeded_map,
        "`seed:7` did not change the lane->chunk map"
    );

    // ...and it changed only the assignment: same segments, same numerics.
    let sorted = |map: &str| {
        let mut parts: Vec<&str> = map.split(',').collect();
        parts.sort_unstable();
        parts.join(",")
    };
    assert_eq!(
        sorted(&identity_map),
        sorted(&rotated_map),
        "`rotate:3` changed the segment set, not just its assignment"
    );
    assert_eq!(
        sorted(&identity_map),
        sorted(&seeded_map),
        "`seed:7` changed the segment set, not just its assignment"
    );
    for (label, sum) in [
        ("default", default_sum),
        ("rotate:3", rotated_sum),
        ("seed:7", seeded_sum),
    ] {
        assert_eq!(
            sum, identity_sum,
            "{label}: permuting the lane->chunk map changed the result"
        );
    }
}

/// The parser, exhaustively, without `set_var`.
#[test]
fn chunk_permutation_parses_env_values() {
    use ChunkPermutation::{Identity, Rotate, Seed};
    let cases: &[(Option<&str>, ChunkPermutation)] = &[
        (None, Identity),
        (Some(""), Identity),
        (Some("   "), Identity),
        (Some("off"), Identity),
        (Some("OFF"), Identity),
        (Some("identity"), Identity),
        (Some("rotate:0"), Rotate(0)),
        (Some("rotate:3"), Rotate(3)),
        (Some(" rotate:3 "), Rotate(3)),
        (Some("seed:0"), Seed(0)),
        (Some("seed:42"), Seed(42)),
        // A typo must not change numerics, so it falls back to the default.
        (Some("rotate:"), Identity),
        (Some("rotate:-1"), Identity),
        (Some("seed:x"), Identity),
        (Some("nonsense"), Identity),
    ];
    for &(raw, want) in cases {
        assert_eq!(
            chunk_permutation_from_raw(raw),
            want,
            "chunk permutation for {raw:?}"
        );
    }
}

/// The reported label must round-trip back to the same permutation.
///
/// The benchmark width line prints this label, and a harness that records an
/// arm by its label must be able to reproduce that arm from the record. A
/// label that did not parse back would make every published row unrepeatable.
#[test]
fn chunk_permutation_label_round_trips() {
    for mode in [
        ChunkPermutation::Identity,
        ChunkPermutation::Rotate(0),
        ChunkPermutation::Rotate(4),
        ChunkPermutation::Seed(0),
        ChunkPermutation::Seed(7),
    ] {
        let label = mode.label();
        assert_eq!(
            chunk_permutation_from_raw(Some(&label)),
            mode,
            "label {label:?} did not round-trip"
        );
    }
}
