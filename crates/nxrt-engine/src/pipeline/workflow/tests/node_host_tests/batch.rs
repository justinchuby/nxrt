use super::*;

#[test]
fn hosted_encoder_source_survives_decoder_rewind_and_refuses_source_switches() -> anyhow::Result<()>
{
    exercise_hosted_encoder_source(false)
}

#[test]
fn hosted_encoder_source_from_native_graph_is_checked_before_decoder() -> anyhow::Result<()> {
    exercise_hosted_encoder_source(true)
}
