//! Liveness after replacing consumers in a provider-owned schedule.

/// Retain the transitive dependencies of every required entry. The caller
/// marks non-removable operations, captured values and observable results
/// as roots, and enumerates physical dependencies of the selected calls.
/// Handles fan-out and non-topological order without recursion. An invalid
/// local index cancels pruning so a stale edge cannot remove a live value.
pub fn live_schedule(
    count: usize,
    mut required: impl FnMut(usize) -> bool,
    mut dependencies: impl FnMut(usize, &mut dyn FnMut(usize)),
) -> Vec<bool> {
    let mut live: Vec<_> = (0..count).map(&mut required).collect();
    let mut pending: Vec<_> = (0..count).filter(|&i| live[i]).collect();
    while let Some(i) = pending.pop() {
        let mut invalid = false;
        dependencies(i, &mut |parent| {
            if let Some(seen) = live.get_mut(parent) {
                if !*seen {
                    *seen = true;
                    pending.push(parent);
                }
            } else {
                invalid = true;
            }
        });
        if invalid {
            return vec![true; count];
        }
    }
    live
}

#[test]
fn shared_and_reordered_dependencies_survive_pruning() {
    let edges: [&[usize]; 6] = [&[3, 4], &[3], &[], &[5], &[5], &[]];
    assert_eq!(
        live_schedule(
            6,
            |i| i < 2,
            |i, add| edges[i].iter().copied().for_each(add)
        ),
        [true, true, false, true, true, true]
    );
    assert_eq!(live_schedule(3, |i| i == 1, |_, add| add(3)), [true; 3]);
}
