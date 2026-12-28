"""Run the CPU and mock state workload matrix from the repository root."""

import os
import subprocess
import sys
from pathlib import Path

# Exact libtest names keep a physical-device variant from entering the default
# run. Each target must report its own successes, even on a Bazel cache hit.
CASES = {
    "onnx-model-package-test": [
        "archive::tests::repack_preserves_shared_executor_and_verifies_all_source_members",
    ],
    "nxrt-loader-test": [
        "weights::tests::concurrent_siblings_share_one_digest_scan_per_typed_span",
        "limits::tests::inline_loading_rejects_external_tensors_before_file_resolution",
    ],
    "nxrt-ep-qnn-test": [
        "mock::tests::shared_binary_feedback_keeps_publication_and_weights_separate",
        "mock::tests::shared_binary_feedback_requires_matching_owner_target_and_static_tensors",
    ],
    "nxrt-executor-test": [
        "selected::native_graph_tests::expert_dispatch_fixture::cache_selection::cold_execution_failure_does_not_publish_a_cached_expert",
        "selected::native_graph_tests::expert_dispatch_fixture::cache_selection::selected_cached_programs_survive_token_rebinding_and_large_batch_bypass",
        "selected::tests::segmented_replay_restores_captured_segment_views_for_eager_seam",
        "selected::tests::stateless::classifier_state_admission_and_inventory_allocate_nothing",
        "selected::tests::stateless::container_predictions_need_no_state_scope_and_do_not_hide_mutable_nodes",
    ],
    "nxrt-session-test": [
        "epcontext_cache::tests::verified_mapping_digest_cache_handles_sibling_reuse_and_live_replacement_safely",
        "epcontext_cache::tests::stage_includes_sparse_values_and_retained_function_bindings",
        "epcontext_cache::tests::device_cache_validates_registered_hardware_before_creating_an_ep",
        "epcontext_cache::tests::reload_restores_varying_axes_and_requires_the_ordered_feedback_interface",
        "plugin_interop::cuda::tests::runtime_api_table_validation_rejects_incomplete_or_mismatched_tables",
        "state::region::fixed::checkpoint::tests::sharing_moves_complete_slot_ranges_in_consumer_order",
        "state::region::fixed::tests::availability_distinguishes_unknown_from_busy_and_checks_every_report",
        "state::region::fixed::tests::prepared_replica_moves_only_the_matching_idle_writer",
        "state::region::fixed::tests::shared_bank_pins_storage_and_standby_without_moving_the_writer",
        "state::region::fixed::tests::standby_and_device_share_one_publication_decision",
        "state::region::fixed::tests::checkpoint_reorders_by_slot_and_requires_the_entire_authorized_set",
        "state::region::fixed::tests::prepared_code_rechecks_capacity_and_never_inherits_slot_authority",
        "state::publication::tests::cancellation_racing_a_typed_move_leaves_exactly_one_writer",
        "state::publication::tests::replay_separates_the_retained_cut_from_the_parent_compare_and_swap",
        "state::region::fixed::tests::host::fixed_return_rejects_partial_groups_and_cancellation_before_moving_host",
        "state::region::fixed::tests::host::host_and_fixed_calls_can_return_to_the_original_writer_atomically",
        "state::region::fixed::tests::transition::private_bank_chain_checks_each_bridge_and_commits_only_the_last_step",
        "state::region::fixed::tests::host::host_chain_moves_writer_once_and_preserves_untouched_slots",
        "state::region::fixed::tests::host::failed_host_attempt_never_retires_the_fixed_head",
        "state::region::fixed::tests::host::promote_across_placements_preserves_direct_edges_and_selected_cuts",
        "state::region::fixed::tests::host::promotion_checks_the_complete_group_and_original_parent",
        "state::region::fixed::tests::transition::admit_complete_bridge_before_read_and_reorder_by_name",
        "state::region::fixed::tests::transition::reuse_committed_checkpoint_without_read_or_host_staging",
        "state::region::fixed::tests::transition::cancellation_during_read_or_upload_stops_before_forward",
        "state::region::fixed::tests::transition::cancelled_successor_cannot_advance_a_replacement_at_the_same_epoch",
        "state::region::fixed::tests::transition::local_drain_releases_source_before_retirement",
        "state::region::fixed::tests::transition::recover_from_saved_checkpoint_after_source_loss_and_failed_upload",
        "state::region::fixed::tests::transition::recover_from_replica_uses_only_the_selected_backing",
        "state::region::fixed::tests::transition::reject_foreign_and_stale_recovery_pins_before_dispatch",
        "state::feedback::resident::tests::cached_feedback_runs_on_matching_hardware_and_rebuilds_on_mismatch",
        "state::feedback::resident::tests::replan_requires_a_clean_device_decline_and_host_authorization",
        "state::feedback::resident::tests::capture_stage_round_trips_only_accepted_device_compilation",
        "state::feedback::resident::tests::requested_capture_propagates_missing_context_and_sink_failure",
        "state::feedback::resident::tests::embedded_feedback_requires_the_exact_target_and_source_before_publication",
        "state::feedback::resident::tests::captured_banks_follow_actual_base_and_wait_for_readers",
        "state::feedback::resident::tests::declined_and_disabled_capture_keep_fixed_feedback",
        "state::feedback::resident::tests::growth::candidate_checkpoint_keeps_every_read_private_and_refunds_on_abort",
        "state::feedback::resident::tests::growth::refused_host_allocation_releases_partial_checkpoint_and_allows_retry",
        "state::feedback::resident::tests::growth::checkpoint_cancellation_retires_even_the_last_completed_destination",
        "state::feedback::resident::tests::growth::failed_checkpoint_capture_identifies_the_unreadable_slot",
        "state::feedback::resident::tests::growth::checkpoint_reads_directly_into_governed_host_storage",
        "state::feedback::resident::tests::growth::staged_checkpoint_rechecks_device_health_before_commit",
        "state::feedback::resident::tests::growth::eager_transfers_fund_the_largest_bridge_before_copying_the_first_slot",
        "state::feedback::resident::tests::growth::paused_growth_consumes_the_shared_host_budget_until_release",
        "state::feedback::resident::tests::growth::quarantine_only_the_runtime_that_lost_a_transfer_or_first_fence",
        "state::feedback::resident::tests::growth::prefetch_budgets_the_full_destination_and_reclaims_cancelled_slots",
        "state::feedback::resident::tests::growth::upload_releases_the_pin_only_after_proven_completion",
        "state::feedback::resident::tests::growth::moves::first_forward_moves_the_writer_in_both_directions",
        "state::feedback::resident::tests::growth::moves::grow_and_move_on_first_forward_then_recover_after_device_loss",
        "state::feedback::resident::tests::growth::takeover_rejects_a_shared_symbol_conflict_before_retiring_device_access",
        "state::feedback::resident::tests::growth::moves::upload_fence_and_backup_failures_leave_host_authoritative",
        "state::feedback::resident::tests::growth::moves::preuploaded_move_rechecks_identity_and_discards_cancelled_outputs",
        "state::feedback::resident::tests::growth::moves::first_device_outputs_stay_scoped_until_commit",
        "state::feedback::resident::tests::growth::moves::first_device_result_cannot_retire_host_after_a_later_lost_fence",
        "state::feedback::resident::tests::growth::standby::equal_profile_switch_commits_only_after_the_first_fenced_forward",
        "state::feedback::resident::tests::growth::standby::equal_profile_retry_shares_the_replica_and_rejects_a_late_result",
        "state::feedback::resident::tests::growth::standby::equal_profile_recovery_uploads_only_the_committed_host_cut",
        "state::feedback::resident::tests::growth::standby::default_handoff_shares_only_a_destination_standby",
        "state::feedback::resident::tests::growth::standby::checkpoint_uses_committed_host_bytes_across_primary_loss",
        "state::feedback::resident::tests::growth::standby::default_handoff_uses_committed_checkpoint_after_primary_loss",
        "state::feedback::resident::tests::growth::standby::default_growth_reuses_checkpoint_without_touching_quarantined_device",
        "state::feedback::resident::tests::growth::standby::failed_checkpoint_upload_never_retries_from_primary",
        "state::feedback::resident::tests::growth::standby::synchronous_device_copies_reserve_every_input_before_io",
        "state::feedback::resident::tests::growth::standby::lost_publish_result_keeps_host_checkpoint_through_primary_failure",
        "state::feedback::resident::tests::growth::standby::quarantine_unlocks_standby_for_new_handoffs_and_snapshots",
        "state::feedback::resident::tests::growth::standby::growth_replans_from_standby_only_after_discarding_partial_transfer",
        "state::feedback::resident::tests::growth::standby::lost_publish_result_keeps_standby_through_primary_failure",
        "state::feedback::resident::tests::growth::standby::retained_checkpoint_follows_the_pin_across_forks_promotion_and_relocation",
        "state::feedback::resident::tests::growth::standby::replica_takeover_preserves_the_committed_host_standby",
        "state::feedback::resident::tests::growth::standby::promoted_host_snapshot_can_recover_after_the_first_device_failure",
        "state::feedback::resident::tests::growth::standby::host_prefetch_yields_to_a_writer_and_only_transfers_complete_versions",
        "state::feedback::resident::tests::growth::standby::failed_second_copy_never_publishes_or_exposes_a_partial_backup",
        "state::feedback::resident::tests::growth::standby::grow_and_commit_with_standby_then_recover_from_a_later_lost_fence",
        "state::feedback::resident::tests::handoff::shared_runtime_rebinds_without_transfers_and_pins_the_original_buffers",
        "state::feedback::resident::tests::handoff::independent_sessions_transfer_both_slots_with_one_slot_of_host_staging",
        "state::feedback::resident::tests::handoff::lost_replay_recaptures_only_on_the_repaired_banks",
        "state::feedback::resident::tests::handoff::migration_racing_writer_and_revocation_cannot_replace_newer_data",
        "state::feedback::resident::tests::handoff::variable_spec_does_not_authorize_a_different_concrete_slot_extent",
        "state::feedback::resident::tests::input::fixed::local_decline_leaves_the_old_feed_and_allows_explicit_host_staging",
        "state::feedback::resident::tests::input::fixed::lost_local_copy_quarantines_both_endpoints_and_never_retries",
        "state::feedback::resident::tests::input::fixed::one_local_copy_per_frame_reuses_both_fixed_endpoints",
        "state::feedback::resident::tests::pinned_cycle_can_diverge_with_independent_loans_on_the_same_attempt",
        "state::feedback::resident::tests::publication::fixed_output_veto_preserves_the_old_result_and_reuses_the_candidate_bank",
        "state::feedback::resident::tests::publication::sibling_failure_or_veto_leaves_the_published_output_and_state_together",
        "state::feedback::tests::sensors::reuse_a_frame_before_publication_and_discard_late_or_cancelled_updates",
        "state::feedback::tests::streaming_ring_wraps_and_flushes_samples_and_cursor_together",
        "state::publication::tests::indexed::pin_many_keeps_sparse_updates_separate_from_shared_embeddings",
    ],
    "nxrt-mobius-test": [
        "state::tests::conformance::iteration::chain_commits_solver_and_draws_together",
        "state::tests::conformance::native_if::only_selected_arm_runs_and_its_draw_commits_with_the_latent",
        "state::tests::conformance::native_loop::loop_cancellation_rolls_back_both_fields_and_the_next_draw",
        "state::tests::conformance::native_loop::loop_scope_does_not_admit_captures_or_implicit_draws",
        "state::tests::conformance::native_scan::chunked_scan_retries_the_whole_sequence_and_hands_off_the_final_carry",
    ],
    "nxrt-engine-test-mobius_assembly_package": [
        "ordinary_and_guarded_sessions_share_packaged_projection_and_bias",
    ],
    "nxrt-engine-test-state_kv_pages": [
        "invoke::slots::workflow::package::checkpoint_matches_loaded_inputs_graphs_and_weights_across_storage",
        "invoke::impossible_projection_never_exports_the_history",
        "invoke::slots::workflow::package::mixed::resume_waits_for_a_successful_turn_before_transferring_authority",
        "invoke::slots::workflow::package::mixed::live_resume_shares_a_cut_and_retries_owner_migration",
        "invoke::slots::workflow::package::mixed::mixed_checkpoint_survives_projection_pressure_and_returns_to_rows",
        "invoke::slots::workflow::package::mixed::cold_restart_rebinds_mixed_slots_after_package_relocation",
        "invoke::slots::workflow::attempt::resumed_attempt_publishes_only_the_selected_owner_and_rng_cut",
        "invoke::slots::workflow::attempt::checkpoint_restores_tensor_carries_rng_and_both_kv_slots",
        "native::old_version_read_and_read_only_export_preserve_source",
        "native::prepared_kv_and_runtime_lowering_share_history_from_one_archive",
        "batch::agents::eight_agents_share_full_pages_and_split_only_partial_tails",
        "invoke::paired::replacements::migration_rejects_a_withdrawn_block_offer_before_import",
        "invoke::paired::replacements::exact_migration_reuses_one_page_across_misaligned_banks",
        "invoke::paired::replacements::unsupported_read_width_falls_back_before_writes_then_resumes_rows",
        "invoke::provenance::packaged_context_identity_and_restore_share_one_mapping",
        "invoke::provenance::projected_context_reads_the_pinned_package_only_after_row_decline",
        "invoke::projected::traffic::projected_decode_borrows_rows_without_flat_history_allocations",
        "invoke::slots::collections::collections_follow_the_selected_step_without_becoming_feedback",
        "invoke::slots::portable::causal_conv_and_gated_delta",
        "invoke::slots::portable::forward_rnn_gru_and_lstm",
        "invoke::slots::portable::overlapping_windows",
        "invoke::slots::portable::paged_attention",
        "invoke::slots::portable::stochastic_denoising_steps",
        "invoke::slots::recovery::every_retained_boundary_matches_serial_on_rows_and_tensor_lowering",
        "invoke::slots::recovery::replay_replaces_two_slot_suffix_only_after_a_complete_retry",
        "invoke::slots::managed_components_share_only_authorized_cuts",
        "invoke::slots::workflow::attempt::mixed_handoff_moves_only_committed_state_under_the_target_budget",
        "invoke::slots::workflow::attempt::replay_restores_the_whole_mixed_turn_and_rejects_stale_attempts",
        "invoke::slots::workflow::managed_workflow_refuses_ambiguous_ownership_and_wrong_ports",
        "invoke::slots::workflow::package::failed_second_page_import_releases_the_first_and_preserves_the_source",
        "invoke::slots::workflow::package::generation::placement::generation_keeps_component_reservations_until_drop",
        "invoke::slots::workflow::package::generation::placement::generation_rejects_invalid_routes_before_publication",
        "invoke::slots::workflow::package::generation::generation_storage_policy_charges_on_use_and_honors_slot_overrides",
        "invoke::slots::workflow::package::generation::generation_storage_policy_follows_live_branches",
        "invoke::slots::workflow::package::generation::generation_storage_policy_rejects_invalid_pages_at_load",
        "invoke::slots::workflow::package::generation::generation_binds_governed_kv_and_prepared_components",
        "invoke::slots::workflow::package::generation::generation_pool_pressure_reclaims_private_pages_and_retries_the_same_turn",
        "invoke::slots::workflow::package::generation::generation_rejects_invalid_pool_and_unknown_slot_before_execution",
        "invoke::slots::workflow::package::managed_files_authorize_before_install_and_retry_from_source",
        "invoke::slots::workflow::package::ordered_profiles_select_one_verified_stage_without_downgrade",
        "invoke::slots::workflow::package::managed_immutable_file_checks_every_worker_and_preserves_conflicts",
        "invoke::slots::workflow::package::mixed::moved_archive_replays_a_mixed_graph_from_a_shared_cut",
        "layers::cancellation_after_twenty_layers_keeps_all_thirty_two_at_one_cut",
        "layers::receipts::delayed_tool_result_needs_its_original_cut_even_after_slot_reuse",
        "layers::receipts::lost_reply_survives_another_commit_and_teardown_without_reexecuting",
        "layers::receipts::memory_waiter_revalidates_its_original_version_after_another_call_commits",
        "layers::sampling::cancelled_sample_after_two_of_four_matches_uninterrupted_generation",
        "layers::sparse::misaligned_checkpoints_restore_32_and_replay_only_the_verified_suffix",
        "negotiation::restoring_a_compiled_context_borrows_inline_and_mapped_bytes",
        "negotiation::only_a_decline_allows_fallback_and_every_failed_stage_retains_its_parent",
        "replica::dispatch::chunks::nineteen_rows_publish_only_the_chosen_prefix",
        "replica::dispatch::import::incomplete_import_retires_its_pages_and_preserves_the_live_history",
        "replica::dispatch::import::resume_and_reorder_imported_branches",
        "replica::dispatch::import::sessions::sibling_sessions_reuse_the_pool_across_batch_changes",
        "replica::dispatch::import::sessions::narrow_retry_displaces_cancelled_wide_rows",
        "replica::dispatch::import::sessions::replacement_decoder_inherits_the_live_table",
    ],
    "nxrt-engine-test-ace_music_v1_flash_e2e": [
        "authored_audio_workflow_preserves_overlap_and_emits_each_sample_once",
        "music_code_checkpoint_resumes_and_forks_at_the_committed_token",
        "resident_window_pipeline_matches_serial_render_and_resets",
    ],
    "nxrt-engine-test": [
        "packaged_context::tests::captured_device_stage_reloads_from_one_archive_in_a_fresh_process",
        "pipeline::state_file::tests::workflow_file_preserves_real_effect_and_output_protocol_continuations_across_workers",
        "pipeline::state_file::tests::expanded_output_names_are_admitted_before_any_payload_read",
        "engine::runtime::tests::native_delta::a_hundred_tool_results_match_fresh_kv_after_a_32k_prompt",
        "engine::runtime::tests::native_delta::dormant_export_preserves_the_live_peer_and_resumes_only_the_pending_delta",
        "engine::runtime::tests::native_delta::middle_edit_recomputes_the_entire_dependent_suffix_at_the_expected_version",
        "engine::runtime::tests::native_delta::recurrent_radix_replays_only_the_gap_after_the_longest_saved_cut",
        "native_decode::cuda::tests::verify_capture_helper_tests::only_unsubmitted_replay_can_retry",
        "native_decode::paged_state::versions::replica::dispatch::shared_projection_declines_overlap_without_holding_the_page_store",
    ],
    "nxrt-session-test-softmax_workspace": [
        "siblings::active_sibling_blocks_growth_but_release_allows_exact_retry",
        "siblings::completed_scratch_is_reusable_before_a_feedback_decision_and_rollback_isolated",
        "siblings::probe::serial_and_overlapping_siblings_reuse_only_completed_scratch",
    ],
}


def main():
    names = [name for cases in CASES.values() for name in cases]
    subprocess.run(
        [
            os.environ.get("BAZEL", "bazelisk"),
            "test",
            "--test_env=NXRT_ORT_LIB=/nonexistent/nxrt-no-ort",
            "--test_arg=--exact",
            "--test_arg=--format=pretty",
            "--test_arg=--color=never",
            *(f"--test_arg={name}" for name in names),
            *sys.argv[1:],
            *(f"//:{target}" for target in CASES),
        ],
        check=True,
    )
    # libtest exits successfully when every filter misses. Renamed, ignored
    # or feature-gated cases must never silently shrink the acceptance suite.
    missing = []
    for target, cases in CASES.items():
        log = Path("bazel-testlogs", target, "test.log")
        lines = set(log.read_text(errors="replace").splitlines())
        missing.extend(
            f"{target}  {name}" for name in cases if f"test {name} ... ok" not in lines
        )
    if missing:
        raise SystemExit(
            "Expected passing tests missing from bazel-testlogs. Check filters, "
            "features and test names:\n" + "\n".join(missing)
        )
    print(f"Verified {len(names)} state checks across {len(CASES)} Bazel targets.")


if __name__ == "__main__":
    main()
