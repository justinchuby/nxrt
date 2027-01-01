use super::*;

#[test]
fn segmented_replay_restores_captured_segment_views_for_eager_seam() {
    replay_fixture(ReplayProbe::Views);
}

#[test]
fn segmented_replay_consumes_deferred_validation_before_returning() {
    replay_fixture(ReplayProbe::Validation { whole: false });
}

#[test]
fn whole_replay_consumes_deferred_validation_before_returning() {
    replay_fixture(ReplayProbe::Validation { whole: true });
}

#[test]
fn whole_replay_retires_failed_launch_after_one_fence() {
    replay_fixture(ReplayProbe::FailedLaunch { whole: true });
}

#[test]
fn segmented_replay_retires_failed_launch_after_one_fence() {
    replay_fixture(ReplayProbe::FailedLaunch { whole: false });
}

#[test]
fn replay_unwind_after_launch_blocks_resubmission_until_recapture() {
    for whole in [true, false] {
        replay_fixture(ReplayProbe::PanicAfterLaunch { whole });
    }
}

#[test]
fn failed_replay_fence_keeps_storage_but_revokes_the_schedule() {
    for whole in [false, true] {
        for launch_failed in [false, true] {
            replay_fixture(ReplayProbe::FailedFence {
                whole,
                launch_failed,
            });
        }
    }
}

#[test]
fn replay_shape_change_completes_the_eager_suffix_before_retirement() {
    replay_fixture(ReplayProbe::Branch);
}
