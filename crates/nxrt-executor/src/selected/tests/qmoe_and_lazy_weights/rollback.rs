use super::*;

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires idle CUDA device; CUDA_VISIBLE_DEVICES=<idle> --ignored"]
fn strict_cuda_failed_build_rolls_back_real_qmoe_producer_and_preserves_sibling() {
    use nxrt_ep_api::executor_artifacts::ExecutorRouteResidencyConfig;
    use nxrt_ep_cuda::weight_paging::DeviceOffloadPolicy;
    use nxrt_memory_governor::{LeaseLedger, MemoryLedger};

    let governor: Arc<dyn nxrt_memory_governor::MemoryAuthority + Send + Sync> =
        Arc::new(MemoryLedger::new(LeaseLedger::new(8 << 30, 0, 0)));
    let policy = DeviceOffloadPolicy {
        enabled: true,
        device_budget_bytes: Some(8 << 30),
        ..DeviceOffloadPolicy::default()
    };
    let provider = match nxrt_ep_cuda::CudaExecutionProvider::
        initialized_with_offload_policy_governor_and_route_config(
            0,
            policy,
            governor,
            ExecutorRouteResidencyConfig::Enabled,
        ) {
        Ok(provider) => Arc::new(provider),
        Err(error) => {
            eprintln!("SKIP: CUDA provider unavailable: {error}");
            return;
        }
    };

    let sibling = crate::session_build::build_with_cuda_requirement(
        static_qmoe_with_optional_decline_tail(false),
        Arc::new(WeightStore::new()),
        provider.clone(),
        true,
        None,
        &Default::default(),
    )
    .expect("build sibling QMoE executor");
    let sibling_id = sibling.instance_id;
    let sibling_before = provider.route_residency_executor_status(sibling_id);
    assert_eq!(sibling_before.producer_nodes, 1);

    let probe = Arc::new(StrictCudaBuildRollbackProbeEp::new(provider.clone()));
    let ep: Arc<dyn ExecutionProvider> = probe.clone();
    let before_claims = provider.executor_artifact_generation_claims();
    let error = match crate::session_build::build_with_cuda_requirement(
        static_qmoe_with_optional_decline_tail(true),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("strict CUDA must reject the injected post-producer decline"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("injected strict-CUDA typed decline after QMoE producer publication"),
        "the initiating build error must remain actionable: {error}"
    );

    let after_claims = provider.executor_artifact_generation_claims();
    let failed_claims = after_claims
        .iter()
        .filter(|claim| !before_claims.contains(claim))
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(
        failed_claims.len(),
        1,
        "the failed preflight must have non-vacuously claimed one exact generation"
    );
    let (failed_executor, failed_generation) = failed_claims[0];
    let failed = provider.route_residency_executor_status(failed_executor);
    let drains = probe.drains.lock().unwrap();
    assert_eq!(
        drains.as_slice(),
        &[(failed_executor, failed_generation, 1)],
        "rollback must observe one real QMoE producer and drain the exact failed generation once; \
         post-error status: {failed:?}"
    );
    assert!(failed.drained);
    assert_eq!(failed.drain_calls, 1);
    assert_eq!(failed.producer_nodes, 0);
    assert_eq!(failed.retained_banks, 0);
    assert!(
        provider
            .retired_executor_artifact_generations()
            .contains(&(failed_executor, failed_generation)),
        "the failed generation must remain tombstoned against ABA revival"
    );
    let failed_graph = static_qmoe_with_optional_decline_tail(false);
    let failed_node = failed_graph.node(NodeId(0));
    let revival = match provider.get_kernel_for_executor(
        provider.executor_artifact_policy().unwrap().provider(),
        failed_executor,
        failed_generation,
        failed_node,
        &[],
        1,
    ) {
        Ok(_) => panic!("a retired failed generation cannot publish another producer"),
        Err(error) => error,
    };
    assert!(
        revival.to_string().contains("retired")
            && revival.to_string().contains("cannot be revived"),
        "unexpected retired-generation diagnostic: {revival}"
    );
    drop(drains);

    let sibling_after = provider.route_residency_executor_status(sibling_id);
    assert_eq!(sibling_after.drain_calls, sibling_before.drain_calls);
    assert_eq!(sibling_after.producer_nodes, sibling_before.producer_nodes);
    assert_eq!(sibling_after.retained_banks, sibling_before.retained_banks);
    let sibling_generation = before_claims
        .iter()
        .find_map(|(executor, generation)| (*executor == sibling_id).then_some(*generation))
        .expect("sibling generation was claimed");
    let stale_teardown = provider
        .drain_executor_artifacts(
            provider.executor_artifact_policy().unwrap().provider(),
            sibling_id,
            failed_generation,
        )
        .expect_err("a stale generation cannot drain the live sibling");
    assert!(
        stale_teardown
            .to_string()
            .contains("refusing to consume another owner's artifacts")
    );
    let policy = provider.executor_artifact_policy().unwrap();
    let foreign_provider =
        nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::from_raw(
            policy.provider().get() + 1,
        );
    let foreign_teardown = provider
        .drain_executor_artifacts(foreign_provider, sibling_id, sibling_generation)
        .expect_err("a foreign provider label cannot drain the live sibling");
    assert!(foreign_teardown.to_string().contains("is foreign"));
    let sibling_after_hostile_teardown = provider.route_residency_executor_status(sibling_id);
    assert_eq!(
        sibling_after_hostile_teardown.drain_calls,
        sibling_before.drain_calls
    );
    assert_eq!(
        sibling_after_hostile_teardown.producer_nodes,
        sibling_before.producer_nodes
    );

    let retry = crate::session_build::build_with_cuda_requirement(
        static_qmoe_with_optional_decline_tail(true),
        Arc::new(WeightStore::new()),
        ep,
        true,
        None,
        &Default::default(),
    )
    .expect("a fresh executor generation must build after rollback");
    let retry_status = provider.route_residency_executor_status(retry.instance_id);
    assert_eq!(retry_status.producer_nodes, 1);
    assert_eq!(retry_status.finalization_attempts, 1);
}

#[test]
fn strict_cuda_partial_multinode_admission_rolls_back_once() {
    let ep =
        Arc::new(BuildTransactionProbeEp::new().with_fail_node("decline_after_two_publications"));
    let error = match crate::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&[
            "first_publication",
            "second_publication",
            "decline_after_two_publications",
        ]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("strict CUDA must reject partial multi-node admission"),
        Err(error) => error,
    };
    let RuntimeError::KernelCreationFailed(failure) = error else {
        panic!("expected a kernel creation failure, not a provider decline: {error}");
    };
    assert_eq!(failure.provider, "build_transaction_probe");
    let crate::KernelCreationFailure { node, source, .. } = *failure;
    assert!(node.contains("decline_after_two_publications"), "{node}");
    assert!(matches!(source, EpError::KernelFailed(message)
        if message.contains("injected kernel admission failure at decline_after_two_publications")));
    assert_probe_rolled_back_once(&ep, 3);
}

#[test]
fn non_strict_cpu_fallback_builds_after_rolling_back_cuda_scope_once() {
    let ep = Arc::new(BuildTransactionProbeEp::new().with_fail_node("decline"));
    let executor = crate::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer", "decline"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        false,
        None,
        &Default::default(),
    )
    .expect("non-strict placement may fall back only after rollback");
    assert_eq!(executor.device_id().device_type, DeviceType::Cpu);
    assert_probe_rolled_back_once(&ep, 2);
    drop(executor);
    assert_probe_rolled_back_once(&ep, 2);
}

#[test]
fn build_finalization_failure_rolls_back_before_executor_owns_teardown() {
    let ep =
        Arc::new(BuildTransactionProbeEp::new().with_finalization(BuildProbeFinalization::Fail));
    let error = match crate::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("provider finalization failure must reject the build"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("injected provider-artifact finalization failure")
    );
    assert_probe_rolled_back_once(&ep, 1);
}

#[test]
fn foreign_generation_finalization_report_rolls_back_exact_build_scope() {
    let ep = Arc::new(
        BuildTransactionProbeEp::new().with_finalization(BuildProbeFinalization::ForeignGeneration),
    );
    let error = match crate::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("foreign generation report must reject the build"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("provider artifact report mismatch")
    );
    assert_probe_rolled_back_once(&ep, 1);
}

#[test]
fn post_preflight_executor_allocation_failure_rolls_back_exact_scope() {
    let ep = Arc::new(BuildTransactionProbeEp::new());
    ep.fail_next_allocation();
    let error = match crate::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("injected executor allocation failure must reject the build"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("device OOM"),
        "unexpected allocation failure: {error}"
    );
    assert_probe_rolled_back_once(&ep, 1);
}

#[test]
fn rollback_failure_preserves_initiating_build_error_and_is_not_retried() {
    let ep = Arc::new(BuildTransactionProbeEp::new().with_fail_node("decline"));
    ep.fail_cleanup();
    let error = match crate::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer", "decline"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("strict CUDA must reject the injected decline"),
        Err(error) => error,
    };
    assert!(
        matches!(
            error,
            RuntimeError::ExecutionProviderArtifactRollbackFailed { .. }
        ),
        "cleanup failure must retain a typed aggregate: {error}"
    );
    let message = error.to_string();
    assert!(message.contains("injected kernel admission failure at decline"));
    assert!(message.contains("injected exact-generation rollback failure"));
    let state = ep.state.lock().unwrap();
    assert_eq!(state.producer_setups, 2);
    assert_eq!(state.drain_attempts, 1);
    assert_eq!(state.drain_completions, 0);
}
