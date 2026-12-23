//! Optional two-phase end-to-end comparison. Keep timing out of correctness gates.
use super::*;
use std::{sync::mpsc::sync_channel, time::Instant};

const REPEATS: usize = 1024;
const MODES: [(bool, bool); 4] = [(false, false), (true, false), (true, true), (false, true)];

fn workload(rows: usize) -> (Tensor, Vec<u8>) {
    // The leading batch dimension never participates in either reduction.
    let seed = input(rows);
    let x = Tensor::from_raw(
        DataType::Float16,
        vec![rows * REPEATS, 3, 4],
        &seed.as_bytes().repeat(REPEATS),
    )
    .unwrap();
    (x, oracle(&seed).as_bytes().repeat(REPEATS))
}

fn compare(round: Option<usize>, shared: bool, overlap: bool) {
    let steps = if round.is_some() { 101 } else { 3 };
    let peak = if shared && !overlap {
        LARGE
    } else {
        LARGE + SMALL
    } * REPEATS as u64;
    let pair = Pair::new(shared, (LARGE + SMALL) * REPEATS as u64);
    let mut first = pair.session(0);
    let (x, expected) = workload(2);
    let feeds = [("X", &x)];
    let mut times = Vec::with_capacity(steps);
    let mut delays = Vec::with_capacity(steps);
    std::thread::scope(|scope| {
        // Same worker and rendezvous in both modes. Serial starts the second
        // reservation only after A completes. Overlap holds both before Run.
        let (prepare, requests) = sync_channel(0);
        let (ready, prepared) = sync_channel(0);
        let (release, released) = sync_channel(0);
        let (finish, results) = sync_channel(0);
        let worker = &pair;
        let second = scope.spawn(move || {
            let mut session = worker.session(1);
            let (x, expected) = workload(1);
            let feeds = [("X", &x)];
            ready.send(()).unwrap();
            for _ in 0..steps {
                requests.recv().unwrap();
                session
                    .prepare_with_device_bindings(&feeds, &mut [])
                    .unwrap()
                    .require_complete()
                    .unwrap();
                ready.send(()).unwrap();
                released.recv().unwrap();
                let start = Instant::now();
                let output = session.run(&feeds).unwrap();
                assert_eq!(output[0].as_bytes(), expected);
                finish.send(start).unwrap();
            }
        });
        prepared.recv().unwrap();
        let mut owners = Vec::new();
        for step in 0..steps {
            let begin = Instant::now();
            first
                .prepare_with_device_bindings(&feeds, &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            let first_owner = if round.is_none() && overlap && step == 0 {
                let active = pair.owners(LARGE * REPEATS as u64);
                assert_eq!(active.len(), 1);
                Some(active[0])
            } else {
                None
            };
            let launch = || {
                prepare.send(()).unwrap();
                prepared.recv().unwrap();
                // Both reservations are live before either Run. Inspect
                // this boundary only in the untimed regression.
                if let Some(id) = first_owner {
                    let live = pair.owners(peak);
                    assert_eq!(live.len(), 2);
                    assert!(live.contains(&id));
                    assert_ne!(live[0], live[1]);
                    for pool in &pair.pools {
                        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 0);
                    }
                }
                release.send(()).unwrap();
            };
            if overlap {
                launch();
            }
            let output = first.run(&feeds).unwrap();
            assert_eq!(output[0].as_bytes(), expected);
            if !overlap {
                launch();
            }
            let started = results.recv().unwrap();
            times.push(begin.elapsed().as_nanos());
            delays.push(started.duration_since(begin).as_nanos());
            let now = pair.owners(peak);
            if step == 0 {
                assert_eq!(now.len(), if shared && !overlap { 1 } else { 2 });
                owners = now;
            } else {
                assert_eq!(now.len(), owners.len());
                assert!(now.iter().all(|id| owners.contains(id)));
            }
        }
        second.join().unwrap();
    });
    pair.drain();
    let Some(round) = round else { return };
    let cold = times.remove(0);
    delays.remove(0);
    times.sort_unstable();
    delays.sort_unstable();
    println!(
        "scratch,{round},{shared},{overlap},{peak},{cold},{},{},{}",
        times[49], times[94], delays[49]
    );
}

#[test]
fn serial_and_overlapping_siblings_reuse_only_completed_scratch() {
    for (shared, overlap) in MODES {
        compare(None, shared, overlap);
    }
}

#[test]
#[ignore = "release timing only, run under the shared host lock"]
fn sibling_schedule() {
    if cfg!(debug_assertions) {
        panic!("build this probe with --release");
    }
    println!("scratch,round,shared,overlap,workspace_bytes,first_ns,p50_ns,p95_ns,b_start_p50_ns");
    let mut modes = MODES;
    for round in 1..=4 {
        for (shared, overlap) in modes {
            compare(Some(round), shared, overlap);
        }
        modes.rotate_left(1);
    }
}
