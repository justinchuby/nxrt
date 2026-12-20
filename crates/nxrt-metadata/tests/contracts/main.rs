//! Share one integration binary for metadata contracts. The other test
//! targets have independent names in the server conformance inventory.
use std::sync::LazyLock;

static SCHEMA_JSON: LazyLock<String> =
    LazyLock::new(|| nxrt_metadata::inference_metadata_schema_json().expect("schema serializes"));
static SCHEMA: LazyLock<serde_json::Value> =
    LazyLock::new(|| serde_json::from_str(&SCHEMA_JSON).expect("generated schema is JSON"));

mod adapter_artifact_compat;
mod audio_feature_inputs;
mod audio_output_contract;
mod automatic_adapter_targets;
mod canonical_graph_abi;
mod catalogue;
mod checkpoint_extensions;
mod compressed_attention_state;
mod ctc_asr_profile;
mod decoder_recognizer_agreement;
mod decoder_workflow_roundtrip;
mod dflash_flat_block;
mod encoder_batching;
mod forward_evolution;
mod gemma4_e2b_workflow;
mod infill_context;
mod metadata_fixtures;
mod output_protocols;
mod read_only_state_abi;
mod recurrent_state;
mod redesign_invariants;
mod schema_sync;
mod session_continuity;
mod state_port_access;
mod static_cache_and_fp8_state;
mod tensor_shape_authority;
mod textproto_fixtures;
mod token_context;
mod tool_protocol;
mod validator_cli;
mod window_schedule;
