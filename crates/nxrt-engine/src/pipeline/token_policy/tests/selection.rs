use super::*;

#[test]
fn real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered() {
    real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered()
 {
    real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered_for_backend(
        EngineDecodeBackend::Ort,
    );
}

#[test]
fn stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage() {
    stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage() {
    stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage_for_backend(
        EngineDecodeBackend::Ort,
    );
}

#[test]
fn real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate() {
    real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate() {
    real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate_for_backend(
        EngineDecodeBackend::Ort,
    );
}
