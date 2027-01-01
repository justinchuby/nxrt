use super::*;

#[test]
fn completed_workspace_warm_runs_retain_original_owner_and_charge() {
    let (mut executor, ep, books, manager) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    let mut identity = None;
    let before = books.callbacks();
    for iteration in 0..8 {
        let before_sync = ep.sync_calls.load(Ordering::Relaxed);
        assert_eq!(
            executor.run(&[("input", &input)]).unwrap()[0].as_bytes(),
            input.as_bytes()
        );
        let used_syncs = ep.sync_calls.load(Ordering::Relaxed) - before_sync;
        if iteration > 0 {
            assert_eq!(
                used_syncs, 1,
                "only the existing request completion boundary"
            );
        }
        let allocations = manager.snapshot().unwrap().allocations;
        assert_eq!(allocations.len(), 1);
        assert_eq!(
            *identity.get_or_insert(allocations[0].identity),
            allocations[0].identity
        );
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.process_used(Tier::Host), 64);
        assert_eq!(
            ep.workspace_allocations.load(Ordering::Relaxed),
            1,
            "iteration {iteration}"
        );
        assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
        assert_eq!(ep.workspace_registry_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            books.callbacks(),
            (before.0 + 1, before.1),
            "warm fitting runs must make zero issuer callbacks, including zero-byte calls"
        );
    }
    drop(executor);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn completed_workspace_pressure_releases_idle_but_cannot_take_active_owner() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    executor.run(&[("input", &input)]).unwrap();
    let registry = ep.workspace_registry.as_ref().unwrap();
    assert_eq!(registry.reclaim(0).unwrap(), 0);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
    executor.restore_completed_workspaces();
    assert_eq!(registry.reclaim(1).unwrap(), 0);
    assert_eq!(books.used(Tier::Host), 64);
    executor.release_workspaces().unwrap();
    assert_eq!(registry.reclaim(1).unwrap(), 64);
    assert_eq!(books.used(Tier::Host), 0);
    executor.run(&[("input", &input)]).unwrap();
    assert_eq!(ep.workspace_allocations.load(Ordering::Relaxed), 2);
    assert_eq!(books.used(Tier::Host), 64);
    drop(executor);
    assert_eq!(registry.reclaim(1).unwrap(), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_growth_replaces_only_the_lane_capacity() {
    let (mut executor, ep, books, manager) = completed_workspace_fixture(true);
    for (elements, expected_capacity, allocations) in [(2, 64, 1), (4, 128, 2), (1, 128, 2)] {
        let input = completed_workspace_input(elements);
        executor.run(&[("input", &input)]).unwrap();
        assert_eq!(books.used(Tier::Host), expected_capacity);
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        assert_eq!(
            ep.workspace_allocations.load(Ordering::Relaxed),
            allocations
        );
    }
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    drop(executor);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_deferred_binding_run_retires_without_new_sync() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    let mut bindings = vec![
        executor
            .allocate_device_binding("input".into(), None, DataType::Float32, vec![2], vec![2])
            .unwrap(),
        executor
            .allocate_device_output_binding("output".into(), DataType::Float32, vec![2], vec![2])
            .unwrap(),
    ];
    bindings[0]
        .write_bytes(0, completed_workspace_input(2).as_bytes())
        .unwrap();
    executor
        .prepare_with_device_bindings(&[], &mut bindings)
        .unwrap()
        .require_complete()
        .unwrap();
    let syncs = ep.sync_calls.load(Ordering::Relaxed);
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    assert_eq!(ep.sync_calls.load(Ordering::Relaxed), syncs);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(matches!(
        executor.workspaces.reuse,
        WorkspaceReuse::Uninitialized
    ));
}

#[test]
fn completed_workspace_failed_validation_cannot_publish_idle_owner() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    ep.fail_next.store(true, Ordering::Relaxed);
    let error = executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap_err();
    assert!(error.to_string().contains("0x40"), "{error}");
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 0);
    assert!(executor.workspaces.reuse.take().is_none());
}

#[test]
fn completed_workspace_installed_capture_is_never_pressure_idle() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    executor.restore_completed_workspaces();
    executor.capture.device_graph = Some(DeviceGraphRegistration::new(
        &executor.ep,
        DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Primary, 1),
    ));
    executor.release_workspaces().unwrap();
    assert!(executor.workspaces.active_mut().step.is_some());
    assert_eq!(
        ep.workspace_registry.as_ref().unwrap().reclaim(1).unwrap(),
        0
    );
    assert_eq!(books.used(Tier::Host), 64);
    executor.capture.device_graph = None;
    executor.release_workspaces().unwrap();
    assert_eq!(
        ep.workspace_registry.as_ref().unwrap().reclaim(1).unwrap(),
        64
    );
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_restore_and_pressure_have_one_owner() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    for _ in 0..16 {
        executor.run(&[("input", &input)]).unwrap();
        let reuse = &executor.workspaces.reuse;
        let registry = ep.workspace_registry.as_ref().unwrap();
        let (owner, reclaimed) = std::thread::scope(|scope| {
            let take = scope.spawn(|| reuse.take());
            let pressure = scope.spawn(|| registry.reclaim(1).unwrap());
            (take.join().unwrap(), pressure.join().unwrap())
        });
        if let Some(owner) = owner {
            assert_eq!(reclaimed, 0);
            assert_eq!(books.used(Tier::Host), 64);
            ep.deallocate_workspace(owner.step.unwrap().buffer).unwrap();
        } else {
            assert_eq!(reclaimed, 64);
        }
        assert_eq!(books.used(Tier::Host), 0);
    }
}

#[test]
fn completed_workspace_no_pressure_capability_keeps_original_retirement() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(false);
    let input = completed_workspace_input(2);
    for _ in 0..3 {
        executor.run(&[("input", &input)]).unwrap();
    }
    assert_eq!(ep.workspace_registry_calls.load(Ordering::Relaxed), 1);
    assert_eq!(ep.workspace_allocations.load(Ordering::Relaxed), 3);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 3);
    assert!(matches!(
        executor.workspaces.reuse,
        WorkspaceReuse::Disabled
    ));
    // The underlying CPU pool, rather than the executor, still retains charge.
    assert_eq!(books.used(Tier::Host), 64);
}

#[test]
fn completed_workspace_zero_requirement_never_enrolls_or_allocates() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    ep.workspace_bytes.store(0, Ordering::Relaxed);
    let before = books.callbacks();
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    assert_eq!(ep.workspace_registry_calls.load(Ordering::Relaxed), 0);
    assert_eq!(books.callbacks(), before);
    assert_eq!(ep.workspace_allocations.load(Ordering::Relaxed), 0);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_failed_release_is_not_retried_or_refunded() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    ep.fail_workspace_release.store(true, Ordering::Relaxed);
    let registry = ep.workspace_registry.as_ref().unwrap();
    let error = registry.reclaim(1).unwrap_err();
    assert!(
        error.to_string().contains("workspace release failure"),
        "{error}"
    );
    assert_eq!(books.used(Tier::Host), 64);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(registry.reclaim(1).unwrap(), 0);
    drop(executor);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 64);
}

#[test]
fn completed_workspace_preparation_without_execution_stays_active_until_drop() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .prepare_with_device_bindings(&[("input", &completed_workspace_input(2))], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert!(executor.workspaces.active_mut().step.is_some());
    assert_eq!(
        ep.workspace_registry.as_ref().unwrap().reclaim(1).unwrap(),
        0
    );
    assert_eq!(books.used(Tier::Host), 64);
    drop(executor);
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn completed_workspace_capture_refuses_prepare_growth_until_retirement() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    executor.restore_completed_workspaces();
    let original = executor
        .workspaces
        .active_mut()
        .step
        .as_ref()
        .unwrap()
        .buffer
        .as_ptr();
    executor.capture.device_graph = Some(DeviceGraphRegistration::new(
        &executor.ep,
        DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Verify, 1),
    ));
    let bigger = completed_workspace_input(4);
    let error = executor
        .prepare_with_device_bindings(&[("input", &bigger)], &mut [])
        .unwrap_err();
    assert!(error.to_string().contains("reset_device_graph"), "{error}");
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .step
            .as_ref()
            .unwrap()
            .buffer
            .as_ptr(),
        original
    );
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
    assert_eq!(books.used(Tier::Host), 64);
    executor.capture.device_graph = None;
    assert_eq!(
        executor
            .prepare_with_device_bindings(&[("input", &bigger)], &mut [])
            .unwrap()
            .require_complete()
            .unwrap()
            .step()
            .capacity
            .minimum(),
        128
    );
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 1);
    assert_eq!(books.used(Tier::Host), 128);
}

#[test]
fn completed_workspace_capture_refuses_eager_growth_and_alignment_changes() {
    let (mut executor, ep, books, _) = completed_workspace_fixture(true);
    executor
        .run(&[("input", &completed_workspace_input(2))])
        .unwrap();
    executor.restore_completed_workspaces();
    let original = executor
        .workspaces
        .active_mut()
        .step
        .as_ref()
        .unwrap()
        .buffer
        .as_ptr();
    executor.capture.device_graph = Some(DeviceGraphRegistration::new(
        &executor.ep,
        DeviceGraphToken::new(executor.graph_owner, DeviceGraphSlot::Primary, 1),
    ));
    let error = executor
        .run(&[("input", &completed_workspace_input(4))])
        .unwrap_err();
    assert!(
        error.to_string().contains("installed device graph"),
        "{error}"
    );
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .step
            .as_ref()
            .unwrap()
            .buffer
            .as_ptr(),
        original
    );
    let alignment = executor
        .workspaces
        .active_mut()
        .step
        .as_ref()
        .unwrap()
        .alignment
        * 2;
    let error = WorkspaceReplacement::for_capture(&executor.capture)
        .check(
            executor.workspaces.active_mut().step.as_ref(),
            WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(64),
                alignment,
                lifetime: WorkspaceLifetime::StepScoped,
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("aligned to"), "{error}");
    assert_eq!(ep.workspace_releases.load(Ordering::Relaxed), 0);
    assert_eq!(books.used(Tier::Host), 64);
    executor.capture.device_graph = None;
    executor
        .run(&[("input", &completed_workspace_input(4))])
        .unwrap();
    assert_eq!(books.used(Tier::Host), 128);
}
