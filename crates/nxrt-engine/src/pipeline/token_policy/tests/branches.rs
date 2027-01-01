use super::*;

#[test]
fn mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths() {
    mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths_for_backend(
        EngineDecodeBackend::Native,
    );
}

#[test]
#[ignore = "explicit ORT reference test; requires ORT runtime"]
fn ort_reference_mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths() {
    mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths_for_backend(
        EngineDecodeBackend::Ort,
    );
}
