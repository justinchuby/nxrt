use super::*;

#[test]
fn named_tensor_turns_lease_validate_and_advance_without_authored_session_cells()
-> anyhow::Result<()> {
    let runtime = test_runtime(lifecycle_workflow());
    assert_eq!(runtime.resolved_state_plan().session_cells().count(), 0);
    let request = || lifecycle_request(1, 1).with_session_id("named-tensor");
    let mut first =
        WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
    let mut stale =
        WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
    let mut host = LifecycleHost::default();
    let lease = SessionLeaseGuard::acquire(&runtime.worker.session_leases, "named-tensor")?;
    let error = first
        .execute_retained_with_host(&mut Some(&mut host))
        .err()
        .context("rejected named turn unexpectedly committed")?;
    assert!(
        format!("{error:#}").contains("already has a turn in flight"),
        "{error:#}"
    );
    assert_eq!((host.setup_runs, host.body_runs), (0, 0));
    assert_eq!(runtime.session_turn_version("named-tensor"), 0);
    drop(lease);
    first.execute_retained_with_host(&mut Some(&mut host))?;
    assert_eq!((host.setup_runs, host.body_runs), (1, 1));
    assert_eq!(runtime.session_turn_version("named-tensor"), 1);
    let mut untouched = LifecycleHost::default();
    let error = stale
        .execute_retained_with_host(&mut Some(&mut untouched))
        .err()
        .context("rejected named turn unexpectedly committed")?;
    assert!(format!("{error:#}").contains("stale"), "{error:#}");
    assert_eq!((untouched.setup_runs, untouched.body_runs), (0, 0));
    let mut aborted =
        WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
    let mut failed = LifecycleHost {
        fail_before_commit: true,
        ..Default::default()
    };
    let error = aborted
        .execute_retained_with_host(&mut Some(&mut failed))
        .err()
        .context("rejected named turn unexpectedly committed")?;
    assert!(
        format!("{error:#}").contains("injected lifecycle pre-commit failure"),
        "{error:#}"
    );
    assert_eq!((failed.setup_runs, failed.body_runs), (1, 1));
    assert_eq!(
        runtime.session_turn_version("named-tensor"),
        1,
        "aborted turns cannot consume a committed version"
    );
    let mut next =
        WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
    next.execute_retained_with_host(&mut Some(&mut host))?;
    assert_eq!(runtime.session_turn_version("named-tensor"), 2);
    let mut before_reset =
        WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
    runtime.reset_session_state("named-tensor")?;
    assert_eq!(
        runtime.session_turn_version("named-tensor"),
        3,
        "reset retains a new incarnation stamp instead of resurrecting version zero"
    );
    assert!(
        format!(
            "{:#}",
            before_reset
                .execute_retained_with_host(&mut Some(&mut untouched))
                .err()
                .context("pre-reset named plan unexpectedly committed")?
        )
        .contains("stale")
    );
    assert_eq!((untouched.setup_runs, untouched.body_runs), (0, 0));
    Ok(())
}

#[test]
fn named_turn_version_overflow_refuses_before_forward_or_reset() -> anyhow::Result<()> {
    let runtime = test_runtime(lifecycle_workflow());
    runtime.worker.session_turn_versions.borrow_mut().insert(
        "exhausted".into(),
        super::super::super::SessionTurnVersion::new(u64::MAX),
    );
    let request = lifecycle_request(1, 1).with_session_id("exhausted");
    let mut plan = WorkflowExecutionPlan::new_hosted(&runtime, request, &["test.loop.lifecycle"])?;
    let mut host = LifecycleHost::default();
    let error = plan
        .execute_retained_with_host(&mut Some(&mut host))
        .err()
        .context("rejected named turn unexpectedly committed")?;
    let message = format!("{error:#}");
    assert!(
        message.contains("exhausted")
            && message.contains(&u64::MAX.to_string())
            && message.contains("fresh session"),
        "{message}"
    );
    assert_eq!(
        (host.setup_runs, host.body_runs),
        (0, 0),
        "version overflow must be checked before an actual forward"
    );
    assert_eq!(runtime.session_turn_version("exhausted"), u64::MAX);
    let error = runtime.reset_session_state("exhausted").unwrap_err();
    assert!(format!("{error:#}").contains("cannot advance"), "{error:#}");
    assert_eq!(runtime.session_turn_version("exhausted"), u64::MAX);
    assert!(runtime.worker.session_outputs.borrow().is_empty());
    assert!(runtime.worker.last_output_publications.borrow().is_empty());
    Ok(())
}

#[test]
fn final_close_releases_version_slots_and_raw_name_reuse_never_revives_old_plans()
-> anyhow::Result<()> {
    let runtime = test_runtime(lifecycle_workflow());
    let request = || lifecycle_request(1, 1).with_session_id("reused-name");
    let mut old = WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
    assert_eq!(runtime.session_turn_version("reused-name"), 0);
    runtime.forget_session("reused-name")?;
    assert!(
        runtime.worker.session_turn_versions.borrow().is_empty(),
        "close releases the complete live slot without retaining a tombstone"
    );
    let mut fresh =
        WorkflowExecutionPlan::new_hosted(&runtime, request(), &["test.loop.lifecycle"])?;
    assert_eq!(runtime.session_turn_version("reused-name"), 0);
    let mut host = LifecycleHost::default();
    let error = old
        .execute_retained_with_host(&mut Some(&mut host))
        .err()
        .context("a closed zero-version incarnation unexpectedly resumed")?;
    assert!(format!("{error:#}").contains("incarnation"), "{error:#}");
    assert_eq!((host.setup_runs, host.body_runs), (0, 0));
    fresh.execute_retained_with_host(&mut Some(&mut host))?;
    assert_eq!(runtime.session_turn_version("reused-name"), 1);
    runtime
        .worker
        .session_turn_versions
        .borrow_mut()
        .get_mut("reused-name")
        .unwrap()
        .value = u64::MAX;
    runtime.forget_session("reused-name")?;
    assert!(
        runtime.worker.session_turn_versions.borrow().is_empty(),
        "final close must release an exhausted version instead of stranding a live owner"
    );
    Ok(())
}

#[test]
fn replacement_version_token_admits_once_and_abort_releases_only_its_placeholder()
-> anyhow::Result<()> {
    let runtime = test_runtime(lifecycle_workflow());
    let staged = runtime.prepare_session_replacement_version("fresh-destination")?;
    assert!(runtime.session_has_active_turn("fresh-destination"));
    assert_eq!(runtime.session_turn_version("fresh-destination"), 0);
    assert!(
        runtime.forget_session("fresh-destination").is_err(),
        "replacement owns the exclusive destination lease until commit or abort"
    );
    drop(staged);
    assert!(
        runtime.worker.session_turn_versions.borrow().is_empty(),
        "aborted new destination must not retain an orphan version slot"
    );
    assert!(!runtime.session_has_active_turn("fresh-destination"));
    runtime
        .prepare_session_replacement_version("fresh-destination")?
        .publish();
    let before = runtime.bind_session_turn_version("fresh-destination")?;
    assert_eq!(before.value, 1);
    let staged = runtime.prepare_session_replacement_version("fresh-destination")?;
    drop(staged);
    assert!(
        runtime.session_version_matches("fresh-destination", &before),
        "aborted replacement must preserve an old destination's exact committed incarnation"
    );
    let same_scalar = super::super::super::PreparedSessionVersionReplacement::prepare(
        &runtime.worker,
        "fresh-destination",
        before.value,
    )?;
    same_scalar.publish();
    assert_eq!(
        runtime.session_turn_version("fresh-destination"),
        before.value
    );
    assert!(
        !runtime.session_version_matches("fresh-destination", &before),
        "fresh origin distinguishes replacement even when legitimate in-memory scalar versions coincide"
    );
    let wrong = runtime.prepare_session_replacement_version("unpublished-source")?;
    let other = test_runtime(lifecycle_workflow());
    assert!(
        wrong
            .ensure_target(&other.worker, "unpublished-source")
            .is_err()
    );
    drop(wrong);
    assert!(
        !runtime
            .worker
            .session_turn_versions
            .borrow()
            .contains_key("unpublished-source")
    );
    runtime.forget_session("fresh-destination")?;
    assert!(runtime.worker.session_turn_versions.borrow().is_empty());
    Ok(())
}

#[test]
fn generic_generation_control_aborts_between_nodes_and_retracts_provisional_output()
-> anyhow::Result<()> {
    let runtime = test_runtime(provisional_lifecycle_workflow());
    let control = GenerationControl::new();
    let mut plan = WorkflowExecutionPlan::new_hosted(
        &runtime,
        lifecycle_request(1, 100).with_generation_control(control.clone()),
        &["test.loop.lifecycle"],
    )?;
    let mut lifecycle = LifecycleHost {
        supports_publication: true,
        cancel_after_body: Some((2, control)),
        ..Default::default()
    };
    let error = plan
        .execute_retained_with_host(&mut Some(&mut lifecycle))
        .err()
        .context("cancelled generation unexpectedly completed")?;
    assert!(matches!(
        error.downcast_ref::<GenerationCancelled>(),
        Some(GenerationCancelled {
            boundary: GenerationBoundary::BeforeWorkflowNode,
        })
    ));
    assert_eq!(lifecycle.setup_runs, 1);
    assert_eq!(
        lifecycle.body_runs, 2,
        "cancellation must stop the remaining 98 iterations"
    );
    assert_eq!(lifecycle.provisional.len(), 1);
    assert_eq!(lifecycle.terminal, ["abort"]);
    assert!(runtime.worker.session_state.borrow().is_empty());
    assert!(runtime.worker.session_outputs.borrow().is_empty());
    assert!(runtime.worker.last_output_publications.borrow().is_empty());
    Ok(())
}

#[test]
fn generic_generation_control_owns_the_commit_race() -> anyhow::Result<()> {
    for cancel_at_commit in [false, true] {
        let runtime = test_runtime(provisional_lifecycle_workflow());
        let authority = GenerationControl::new();
        let cancellation = authority.clone();
        let control = authority.clone().with_checkpoint(move |boundary| {
            if cancel_at_commit && boundary == GenerationBoundary::BeforeSemanticCommit {
                assert!(cancellation.cancel());
            }
            Ok(())
        });
        let mut plan = WorkflowExecutionPlan::new_hosted(
            &runtime,
            lifecycle_request(1, 2).with_generation_control(control),
            &["test.loop.lifecycle"],
        )?;
        let mut lifecycle = LifecycleHost {
            supports_publication: true,
            ..Default::default()
        };
        let result = plan.execute_retained_with_host(&mut Some(&mut lifecycle));
        if cancel_at_commit {
            assert!(matches!(
                result
                    .err()
                    .and_then(|error| error.downcast::<GenerationCancelled>().ok()),
                Some(GenerationCancelled {
                    boundary: GenerationBoundary::BeforeSemanticCommit,
                })
            ));
            assert_eq!(lifecycle.terminal, ["abort"]);
        } else {
            result?;
            assert_eq!(lifecycle.terminal, ["commit"]);
            assert!(
                !authority.cancel(),
                "committed state cannot be cancelled retroactively"
            );
        }
    }
    Ok(())
}

#[test]
fn generic_provisional_transport_observes_revisions_then_exact_terminal_outcome()
-> anyhow::Result<()> {
    let workflow = provisional_lifecycle_workflow();
    let receiver = || {
        crate::pipeline::PublicationReceiver::new(
            &workflow,
            crate::application::transport::Limits {
                items: 8.try_into().unwrap(),
                bytes: 1024.try_into().unwrap(),
            },
        )
    };
    let runtime = test_runtime(workflow.clone());
    let mut plan = WorkflowExecutionPlan::new_hosted(
        &runtime,
        lifecycle_request(1, 2),
        &["test.loop.lifecycle"],
    )?;
    let mut lifecycle = LifecycleHost {
        supports_publication: true,
        receiver: Some(receiver()),
        ..Default::default()
    };
    {
        let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
        plan.execute_retained_with_host(&mut host)?;
    }
    assert_eq!(lifecycle.provisional.len(), 3);
    assert!(
        lifecycle
            .provisional
            .iter()
            .all(|(output, stream, finality)| {
                output == "answer" && stream == "main" && *finality == OutputFinality::Provisional
            }),
        "the transport receives only typed provisional revisions before commit"
    );
    assert_eq!(lifecycle.terminal, ["commit"]);

    assert_eq!(
        lifecycle
            .receiver
            .as_ref()
            .unwrap()
            .committed()
            .chunks("answer", "main")
            .count(),
        2
    );
    lifecycle.receiver = Some(receiver());
    let mut failing_plan = WorkflowExecutionPlan::new_hosted(
        &runtime,
        lifecycle_request(1, 1),
        &["test.loop.lifecycle"],
    )?;
    lifecycle.provisional.clear();
    lifecycle.terminal.clear();
    lifecycle.abort_streams.clear();
    lifecycle.fail_before_commit = true;
    {
        let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
        let error = match failing_plan.execute_retained_with_host(&mut host) {
            Ok(_) => panic!("pre-commit failure must abort provisional output"),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains("injected lifecycle pre-commit failure"));
    }
    assert_eq!(lifecycle.provisional.len(), 1);
    assert_eq!(lifecycle.terminal, ["abort"]);
    assert!(lifecycle.receiver.as_ref().unwrap().preview().is_none());
    assert_eq!(
        lifecycle
            .receiver
            .as_ref()
            .unwrap()
            .committed()
            .chunks("answer", "main")
            .count(),
        0
    );
    assert_eq!(
        lifecycle.abort_streams,
        vec![OutputStreamBaseline {
            output: "answer".to_string(),
            stream: OutputStreamId("main".to_string()),
            head: 0,
            sequence: 0,
            lineage: 0,
            closed: false,
        }]
    );
    Ok(())
}

#[test]
fn per_token_cursor_runs_setup_once_before_multiple_iterations() -> anyhow::Result<()> {
    let workflow = lifecycle_workflow();
    let runtime = test_runtime(workflow);
    let mut lifecycle = LifecycleHost::default();
    let mut cursor = {
        let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
        WorkflowGenerationCursor::start(
            &runtime,
            lifecycle_request(1, 2),
            &["test.loop.lifecycle"],
            &mut host,
        )?
    };
    assert_eq!(lifecycle.setup_runs, 1);
    assert_eq!(lifecycle.body_runs, 0);
    {
        let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
        assert!(cursor.advance(&runtime, &mut host)?);
        assert!(cursor.advance(&runtime, &mut host)?);
        assert!(!cursor.advance(&runtime, &mut host)?);
    }
    assert_eq!(lifecycle.setup_runs, 1);
    assert_eq!(lifecycle.body_runs, 2);
    Ok(())
}

#[test]
fn per_token_cursor_declines_typed_revisions_before_starting_a_turn() {
    let mut workflow = lifecycle_workflow();
    workflow.outputs.insert(
        "answer".to_string(),
        nxrt_metadata::WorkflowOutput {
            contract: serde_yaml::from_str("{ dtype: int64, shape: [sequence] }")
                .expect("revision output contract"),
            role: nxrt_metadata::WorkflowOutputRole::Tensor,
            family: nxrt_metadata::WorkflowOutputFamily::Revisions {
                version: TYPED_REVISION_PROTOCOL_VERSION.to_string(),
            },
            value_range: None,
            stage: nxrt_metadata::OutputStage::PreAdapter,
            media: None,
        },
    );
    let runtime = test_runtime(workflow);
    let error = match WorkflowGenerationCursor::start(
        &runtime,
        lifecycle_request(1, 2),
        &["test.loop.lifecycle"],
        &mut None,
    ) {
        Ok(_) => panic!("the specialized cursor must decline typed revision publication"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("typed revision output publication needs the generic turn transaction"),
        "{error:#}"
    );
}

#[test]
fn generic_path_executes_workflow_when_cursor_declines_topology() -> anyhow::Result<()> {
    let mut workflow = lifecycle_workflow();
    let prefix = workflow
        .components
        .get("setup")
        .expect("fixture declares setup")
        .clone();
    workflow.components.insert("prefix".to_string(), prefix);
    workflow.steps.insert(
        0,
        nxrt_metadata::WorkflowStep::Invoke {
            component: "prefix".to_string(),
            inputs: BTreeMap::from([("value".to_string(), "seed".to_string())]),
            outputs: BTreeMap::from([("value".to_string(), "prefix.value".to_string())]),
            state_groups: Default::default(),
        },
    );
    let nxrt_metadata::WorkflowStep::Loop { setup, .. } =
        workflow.steps.get_mut(1).expect("fixture loop remains")
    else {
        panic!("second step is the lifecycle loop");
    };
    let nxrt_metadata::WorkflowStep::Invoke { inputs, .. } =
        setup.first_mut().expect("fixture setup remains")
    else {
        panic!("setup step is an invocation");
    };
    inputs.insert("value".to_string(), "prefix.value".to_string());

    let runtime = test_runtime(workflow);
    let error = match WorkflowGenerationCursor::start(
        &runtime,
        lifecycle_request(0, 3),
        &["test.loop.lifecycle"],
        &mut None,
    ) {
        Ok(_) => panic!("the per-token cursor must decline a multi-step root"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("one generation loop"),
        "{error:#}"
    );
    assert!(
        error.downcast_ref::<PerTokenCursorIneligible>().is_some(),
        "a valid topology decline must remain distinct from package validation failure: {error:#}"
    );

    let mut plan = WorkflowExecutionPlan::new_hosted(
        &runtime,
        lifecycle_request(0, 3),
        &["test.loop.lifecycle"],
    )?;
    let mut lifecycle = LifecycleHost::default();
    {
        let mut host: Option<&mut dyn WorkflowNodeHost> = Some(&mut lifecycle);
        plan.execute_retained_with_host(&mut host)?;
    }

    assert_eq!(lifecycle.prefix_runs, 1);
    assert_eq!(lifecycle.setup_runs, 1);
    assert_eq!(lifecycle.body_runs, 0);
    Ok(())
}
