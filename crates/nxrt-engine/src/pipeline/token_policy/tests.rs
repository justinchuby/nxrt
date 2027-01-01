use super::*;
use crate::{
    Engine, EngineConfig, EngineDecodeBackend, GenerateConstraint, GeneratePrompt, GenerateRequest,
};
fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/onnx_genai_workflows/hosted_token_policy")
}
fn engine(backend: EngineDecodeBackend) -> Engine {
    Engine::from_dir(
        &fixture(),
        EngineConfig {
            decode_backend: backend,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
    .unwrap()
}
fn copied_fixture() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    for entry in std::fs::read_dir(fixture()).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), root.path().join(entry.file_name())).unwrap();
    }
    root
}
fn write_graph_sampler(root: &std::path::Path) {
    std::fs::write(root.join("sampler.onnx.textproto"),r#"ir_version: 10
opset_import { domain: "" version: 21 }
graph {name: "authored_graph_owned_sampler"
 node {input: "logits" output: "token" op_type: "ArgMax" attribute {name: "axis" i: -1 type: INT} attribute {name: "keepdims" i: 1 type: INT}}
 node {output: "active" op_type: "Constant" attribute {name: "value" type: TENSOR t {data_type: 9 dims: 1 int32_data: 1}}}
 input {name: "logits" type {tensor_type {elem_type: 1 shape {dim {dim_value: 1} dim {dim_value: 32}}}}}
 output {name: "token" type {tensor_type {elem_type: 7 shape {dim {dim_value: 1} dim {dim_value: 1}}}}}
 output {name: "active" type {tensor_type {elem_type: 9 shape {dim {dim_value: 1}}}}}
}
"#).unwrap();
}
fn request(options: GenerateOptions) -> PipelineGenerateRequest {
    let mut logits = vec![-20.; 32];
    logits[4] = 20.;
    logits[5] = 10.;
    PipelineGenerateRequest::new(GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![4]),
        options,
    })
    .with_input(
        "request.media",
        Value::from_slice_f32(&logits, &[1, 32]).unwrap(),
    )
}

fn capped_native(path: &std::path::Path) -> Engine {
    Engine::from_dir(
        path,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            context_limit: std::num::NonZeroUsize::new(16),
            ..Default::default()
        },
    )
    .unwrap()
}

fn interpreted_computed_media_runtime_policy_masks_a_real_forbidden_raw_argmax_for_backend(
    backend: EngineDecodeBackend,
) {
    {
        let mut engine = engine(backend);
        assert!(
            !engine.holds_decode_core(),
            "fixture must use graph interpretation, not fused decode"
        );
        let result = engine
            .generate_with_pipeline_request(request(GenerateOptions {
                max_new_tokens: 1,
                ..Default::default()
            }))
            .unwrap();
        assert_eq!(result.token_ids.as_slice(), [4]);
        for greedy in [true, false] {
            let result = engine
                .generate_with_pipeline_request(request(GenerateOptions {
                    greedy,
                    temperature: 1.,
                    top_k: 0,
                    top_p: 1.,
                    max_new_tokens: 1,
                    constraint: Some(GenerateConstraint::Regex {
                        pattern: "world".into(),
                        prefix: String::new(),
                    }),
                    ..Default::default()
                }))
                .unwrap();
            assert_eq!(result.token_ids.as_slice(), [5]);
            assert_eq!(result.text.trim(), "world");
        }
    }
}

fn interpreted_policy_budget_zero_one_and_live_end_force_actual_selection_for_backend(
    backend: EngineDecodeBackend,
) {
    use crate::reasoning::{ReasoningBudget, ReasoningBudgetSpec};
    let mut engine = engine(backend);
    let tokenizer = Tokenizer::from_file(fixture().join("tokenizer.json")).unwrap();
    for (limit, manual, expected) in [
        (Some(0), false, vec![23, 24, 4]),
        (Some(1), false, vec![4, 23, 24]),
        (None, true, vec![23, 24, 4]),
    ] {
        let budget = ReasoningBudget::resolve(
            &tokenizer,
            ReasoningBudgetSpec {
                start_sequences: vec![vec![22]],
                initially_active: false,
                end_sequences: vec![vec![23, 24]],
                forced_tokens: vec![],
                prefix_tokens: vec![22],
                max_tokens: limit,
            },
        )
        .unwrap();
        if manual {
            budget.control().request_end().unwrap();
        }
        let result = engine
            .generate_with_pipeline_request(request(GenerateOptions {
                max_new_tokens: 3,
                reasoning_budget: Some(budget),
                ..Default::default()
            }))
            .unwrap();
        assert_eq!(result.token_ids.as_slice(), expected);
    }
}

fn invalid_interpreted_prefix_rejects_before_admission_output_and_nodes_then_retries_for_backend(
    backend: EngineDecodeBackend,
) {
    let tokenizer = Tokenizer::from_file(fixture().join("tokenizer.json")).unwrap();
    let scope = crate::ProcessorAllocationScope::standalone(4);
    let error = PreparedTokenPolicy::prepare_selection(
        &GenerateOptions::default(),
        &[4, 5],
        &tokenizer,
        scope.clone(),
        None,
        SelectionVocabulary::fixed(32).unwrap(),
    )
    .err()
    .expect(
        "owned two-token prompt must obtain its actual eight Host bytes before processor admission",
    );
    assert!(
        error
            .chain()
            .any(|cause| cause.is::<nxrt_memory_api::MemoryError>()),
        "prompt payload refusal must retain the canonical typed memory cause: {error:#}"
    );
    let retry = scope
        .allocate::<TokenId>(1, crate::ProcessorAllocationRole::History)
        .expect("refused prompt must leave the same actual quota available for retry");
    assert_eq!(retry.len(), 1);
    drop(retry);
    let mut config = EngineConfig {
        decode_backend: backend,
        ..Default::default()
    };
    config.scheduler.max_total_tokens = 4;
    config.scheduler.max_batch_size = 1;
    let mut engine = Engine::from_dir(&fixture(), config).unwrap();
    for _ in 0..8 {
        let mut admitted = false;
        let mut publications = 0;
        let mut on_admitted = || {
            admitted = true;
        };
        let mut callback = |_event: crate::GenerateToken| {
            publications += 1;
            Ok(())
        };
        let error = engine
            .generate_with_pipeline_callbacks(
                request(GenerateOptions {
                    max_new_tokens: 1,
                    constraint: Some(GenerateConstraint::Regex {
                        pattern: "world".into(),
                        prefix: "invalid".into(),
                    }),
                    ..Default::default()
                }),
                Some(&mut on_admitted),
                Some(&mut callback),
            )
            .unwrap_err();
        assert!(
            !admitted,
            "invalid prefix must not release a first SSE/admitted frame: {error:#}"
        );
        assert_eq!(publications, 0);
        assert!(
            engine.component_invocations().is_empty(),
            "no stateful or stateless graph may execute before prefix admission"
        );
    }
    let result = engine
        .generate_with_pipeline_request(request(GenerateOptions {
            max_new_tokens: 1,
            ..Default::default()
        }))
        .unwrap();
    assert_eq!(
        result.token_ids.as_slice(),
        [4],
        "failed preparation must return scheduler admission for a valid same-runtime retry"
    );
}

fn live_end_after_real_graph_forward_and_aborted_turn_restore_effects_and_control_isolation_for_backend(
    backend: EngineDecodeBackend,
) {
    use crate::reasoning::{ReasoningBudget, ReasoningBudgetSpec};
    let tokenizer = Tokenizer::from_file(fixture().join("tokenizer.json")).unwrap();
    let budget = || {
        ReasoningBudget::resolve(
            &tokenizer,
            ReasoningBudgetSpec {
                start_sequences: vec![vec![22]],
                initially_active: false,
                end_sequences: vec![vec![23, 24]],
                forced_tokens: vec![],
                prefix_tokens: vec![22],
                max_tokens: None,
            },
        )
        .unwrap()
    };
    let mut engine = engine(backend);
    let first = budget();
    let end = first.control();
    let fired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let observed = std::sync::Arc::clone(&fired);
    let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == super::super::GenerationBoundary::AfterDecoderForward
            && !fired.swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            end.request_end()?;
        }
        Ok(())
    });
    let result = engine
        .generate_with_pipeline_request(
            request(GenerateOptions {
                max_new_tokens: 3,
                reasoning_budget: Some(first),
                ..Default::default()
            })
            .with_session_id("effect-session")
            .with_generation_control(control),
        )
        .unwrap();
    assert!(
        observed.load(std::sync::atomic::Ordering::Acquire),
        "live control must be issued after actual graph execution"
    );
    assert_eq!(result.token_ids.as_slice(), [23, 24, 4]);
    // Effect cursors advance once per committed workflow transaction,
    // not once per graph invocation (turn_transaction::stage_effects).
    assert_eq!(engine.component_invocations().get("target"), Some(&3));
    assert_eq!(
        engine.workflow_session_effect_cursor("effect-session", "model_effect"),
        Some(1)
    );
    let failed = budget();
    let failed_end = failed.control();
    let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
        if boundary == super::super::GenerationBoundary::AfterDecoderForward {
            failed_end.request_end()?;
            anyhow::bail!("injected failure after actual target graph and staged effect");
        }
        Ok(())
    });
    let mut events = 0;
    let mut callback = |_event: crate::GenerateToken| {
        events += 1;
        Ok(())
    };
    let error = engine
        .generate_with_pipeline_callbacks(
            request(GenerateOptions {
                max_new_tokens: 3,
                reasoning_budget: Some(failed),
                ..Default::default()
            })
            .with_session_id("effect-session")
            .with_generation_control(control),
            None,
            Some(&mut callback),
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("injected failure"));
    assert_eq!(events, 0);
    assert_eq!(
        engine.workflow_session_effect_cursor("effect-session", "model_effect"),
        Some(1),
        "actual staged graph effect must roll back"
    );
    let retry = engine
        .generate_with_pipeline_request(
            request(GenerateOptions {
                max_new_tokens: 1,
                reasoning_budget: Some(budget()),
                ..Default::default()
            })
            .with_session_id("effect-session"),
        )
        .unwrap();
    assert_eq!(
        retry.token_ids.as_slice(),
        [4],
        "aborted prior turn's live reasoning authority must not close this new turn"
    );
    assert_eq!(
        engine.workflow_session_effect_cursor("effect-session", "model_effect"),
        Some(2)
    );
}

fn constant_binding_and_declared_auxiliary_generation_never_advertise_complete_metrics_for_backend(
    backend: EngineDecodeBackend,
) {
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    use std::sync::Arc;
    {
        for auxiliary in [false, true] {
            let root = copied_fixture();
            let path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            metadata["schema_version"] = serde_json::json!("v2");
            let workflow = &mut metadata["pipeline"]["workflow"];
            workflow["components"]
                .as_object_mut()
                .unwrap()
                .remove("select");
            workflow["components"]["keep_active"] = serde_json::json!({"implementation":{"kind":"binding"},"ports":{"inputs":{"flag":{"dtype":"bool","shape":[1]}},"outputs":{"flag":{"dtype":"bool","shape":[1]}}}});
            workflow["inputs"]["literal.tokens"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1,1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":4});
            let mut body = vec![
                serde_json::json!({"kind":"invoke","component":"keep_active","inputs":{"flag":"active"},"outputs":{"flag":"next.active"}}),
            ];
            let emitted = if auxiliary {
                std::fs::write(
                    root.path().join("aux_tokens.onnx.textproto"),
                    r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_input_preparation"
 node {input:"x" output:"y" op_type:"Identity"}
 input {name:"x" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
 output {name:"y" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
}"#,
                )
                .unwrap();
                workflow["components"]["helper_tokens"] = serde_json::json!({"implementation":{"kind":"onnx","artifact":"aux_tokens.onnx.textproto"},"ports":{"inputs":{"x":{"dtype":"int64","shape":[1,1]}},"outputs":{"y":{"dtype":"int64","shape":[1,1]}},"roles":{"y":"token_ids"}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}});
                body.push(serde_json::json!({"kind":"invoke","component":"helper_tokens","inputs":{"x":"literal.tokens"},"outputs":{"y":"prepared.tokens"}}));
                "prepared.tokens"
            } else {
                "literal.tokens"
            };
            body.push(serde_json::json!({"kind":"emit","value":emitted,"output":"tokens","mode":"append"}));
            workflow["steps"] = serde_json::json!([{"kind":"loop","setup":[],"steps":body,"continue_when":"active","max_iterations":"request.limit","termination":"predicate","carried":[{"cell":"active","next":"next.active"}]}]);
            std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
            let mut engine = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
            .unwrap();
            let metrics = Arc::new(ExecutionMetrics::default());
            let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
            let active = metrics.queued();
            active.start().unwrap();
            let result = engine
                .generate_with_pipeline_request(request(GenerateOptions {
                    max_new_tokens: 1,
                    ..Default::default()
                }))
                .unwrap();
            assert_eq!(result.token_ids.as_slice(), [4]);
            let snapshot = metrics.snapshot();
            assert_eq!(snapshot.ordinary_forwards, 0);
            assert_eq!(snapshot.unclassified_forwards, 0);
            assert!(
                snapshot.incomplete_observations > 0,
                "{backend:?}, auxiliary={auxiliary}"
            );
            assert_eq!(
                engine.component_invocations().get("helper_tokens").copied(),
                auxiliary.then_some(1)
            );
            if backend == EngineDecodeBackend::Native {
                assert_eq!(
                    engine.native_component_run_count(),
                    Some(u64::from(auxiliary))
                );
            }
        }
    }
}

fn real_recurrent_decoder_without_logical_context_executes_but_is_explicitly_uncovered_for_backend(
    backend: EngineDecodeBackend,
) {
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    use std::sync::Arc;
    {
        let root = copied_fixture();
        std::fs::write(root.path().join("prepare.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"prepare_actual_sequence"
 node {input:"ids" output:"prepared" op_type:"Identity"}
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
 output {name:"prepared" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
}"#).unwrap();
        let scores = (0..32)
            .map(|id| {
                if id == 4 {
                    "float_data:20"
                } else {
                    "float_data:-20"
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        std::fs::write(root.path().join("recurrent.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_recurrent_accumulator"
 initializer {name:"scores" dims:1 dims:1 dims:32 data_type:1 __SCORES__}
 initializer {name:"axis" dims:1 data_type:7 int64_data:0}
 node {input:"ids" output:"ids_f32" op_type:"Cast" attribute {name:"to" i:1 type:INT}}
 node {input:"ids_f32" output:"sum" op_type:"ReduceSum" attribute {name:"keepdims" i:0 type:INT}}
 node {input:"sum" input:"axis" output:"row_sum" op_type:"Unsqueeze"}
 node {input:"history" input:"row_sum" output:"next_history" op_type:"Add"}
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
 input {name:"history" type {tensor_type {elem_type:1 shape {dim {dim_value:1}}}}}
 output {name:"scores" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
 output {name:"next_history" type {tensor_type {elem_type:1 shape {dim {dim_value:1}}}}}
}
"#.replace("__SCORES__", &scores)).unwrap();
        let path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        metadata["schema_version"] = serde_json::json!("v2");
        let token = serde_json::json!({"dtype":"int64","shape":[1,"Any"],"batch_layout":{"kind":"request_aligned","axis":0}});
        let history = serde_json::json!({"dtype":"float32","shape":[1]});
        let workflow = &mut metadata["pipeline"]["workflow"];
        workflow["effects"] = serde_json::json!({});
        let mut select = workflow["components"]["select"].clone();
        select["ports"]["inputs"]["logits"]["shape"] = serde_json::json!([1, 1, 32]);
        select["ports"]["outputs"]["done"] = serde_json::json!({"dtype":"bool","shape":[1]});
        workflow["components"] = serde_json::json!({
                "prepare":{"implementation":{"kind":"onnx","artifact":"prepare.onnx.textproto"},"ports":{"inputs":{"ids":token.clone()},"outputs":{"prepared":token.clone()}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}},
                "decoder":{"implementation":{"kind":"onnx","artifact":"recurrent.onnx.textproto"},"ports":{"inputs":{"ids":token.clone(),"history":history.clone()},"outputs":{"scores":{"dtype":"float32","shape":[1,1,32],"batch_layout":{"kind":"request_aligned","axis":0}},"next_history":history.clone()},"roles":{"ids":"token_ids","scores":"logits"}},"contract":{"id":"onnx-genai.autoregressive-decode","version":"1.0"}},
                "select":select});
        workflow["inputs"]["initial.history"] = serde_json::json!({"contract":history.clone(),"role":{"kind":"opaque"},"source":{"kind":"application","name":"history_seed"},"required":true});
        workflow["inputs"]["sequence.capacity"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":16});
        workflow["state"]["history"] = serde_json::json!({"contract":history,"class":"semantic","scope":"invocation","initializer":"initial.history","recurrence":{"kind":"invariant"},"management":"workflow"});
        workflow["state"]["sequence"] = serde_json::json!({"contract":token,"class":"semantic","scope":"invocation","initializer":"request.prompt","recurrence":{"kind":"bounded","axis":1,"max":"sequence.capacity"},"management":"workflow"});
        workflow["inputs"]["initial.done"] = serde_json::json!({"contract":{"dtype":"bool","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":false});
        workflow["state"]["done"] = serde_json::json!({"contract":{"dtype":"bool","shape":[1]},"class":"semantic","scope":"invocation","initializer":"initial.done","recurrence":{"kind":"invariant"},"management":"workflow"});
        workflow["state"]["history"]["service_group"] = serde_json::json!("accumulator");
        workflow["state"]["history"]["management"] = serde_json::json!("runtime");
        workflow["state"]["history"]["release_boundary"] = serde_json::json!("invocation");
        workflow["state"]["history"]["contract"]["batch_layout"] =
            serde_json::json!({"kind":"request_aligned","axis":0});
        for direction in ["inputs", "outputs"] {
            let port = if direction == "inputs" {
                "history"
            } else {
                "next_history"
            };
            workflow["components"]["decoder"]["ports"][direction][port]["batch_layout"] =
                serde_json::json!({"kind":"request_aligned","axis":0});
        }
        for control in ["active", "done"] {
            workflow["state"][control]["contract"]["batch_layout"] =
                serde_json::json!({"kind":"request_aligned","axis":0});
            workflow["components"]["select"]["ports"]["outputs"][control]["batch_layout"] =
                serde_json::json!({"kind":"request_aligned","axis":0});
        }
        let accepted = serde_json::json!({"dtype":"int64","shape":[1],"batch_layout":{"kind":"request_aligned","axis":0}});
        workflow["inputs"]["initial.accepted"] = serde_json::json!({"contract":accepted.clone(),"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":0});
        workflow["state"]["accepted"] = serde_json::json!({"contract":accepted.clone(),"class":"semantic","scope":"invocation","initializer":"initial.accepted","recurrence":{"kind":"invariant"},"management":"workflow"});
        workflow["components"]["select"]["ports"]["outputs"]["accepted_len"] = accepted;
        workflow["serving"] = serde_json::json!({"active":"active","done":"done","accepted_len":"accepted","state_service":{"groups":{"accumulator":{"binding":{"kind":"recurrent","layout":"scalar_accumulator","update":{"kind":"replace"},"ports":{"decoder":{"history":{"input":"history","output":"next_history"}}}}}}}});
        workflow["steps"] = serde_json::json!([{"kind":"loop","setup":[{"kind":"invoke","component":"prepare","inputs":{"ids":"request.prompt"},"outputs":{"prepared":"prepared.prompt"}}],"steps":[{"kind":"invoke","component":"decoder","inputs":{"ids":"sequence","history":"history"},"outputs":{"scores":"actual.logits","next_history":"updated.history"}},{"kind":"invoke","component":"select","inputs":{"logits":"actual.logits"},"outputs":{"token":"selected.token","active":"next.active","done":"next.done","accepted_len":"next.accepted"}},{"kind":"emit","value":"selected.token","output":"tokens","mode":"append"}],"continue_when":"active","max_iterations":"request.limit","termination":"predicate","carried":[{"cell":"active","next":"next.active"},{"cell":"done","next":"next.done"},{"cell":"accepted","next":"next.accepted"},{"cell":"sequence","initial":"prepared.prompt","next":"selected.token"},{"cell":"history","next":"updated.history"}]}]);
        std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
        let mut engine = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!engine.holds_decode_core());
        assert!(engine.supports_runtime_sampling());
        let metrics = Arc::new(ExecutionMetrics::default());
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let active = metrics.queued();
        active.start().unwrap();
        let mut input = request(GenerateOptions {
            max_new_tokens: 2,
            ..Default::default()
        });
        input.request.prompt = GeneratePrompt::TokenIds(vec![4, 5, 6]);
        // Runtime-owned recurrent storage is bootstrapped by the caller's
        // declared application input, not an invented scalar/KV seed.
        let input = input.with_input("history_seed", Value::from_slice_f32(&[0.0], &[1]).unwrap());
        let result = engine.generate_with_pipeline_request(input).unwrap();
        assert_eq!(result.token_ids.as_slice(), [4, 4]);
        assert_eq!(engine.component_invocations().get("decoder"), Some(&2));
        assert_eq!(engine.component_invocations().get("prepare"), Some(&1));
        if backend == EngineDecodeBackend::Native {
            assert_eq!(engine.native_component_run_count(), Some(3));
        }
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.unclassified_forwards, 2);
        assert!(snapshot.incomplete_observations > 0);
        assert_eq!(
            snapshot.maximum_context, 0,
            "no physical scalar carry extent may counterfeit logical context3→4"
        );
        assert_eq!(snapshot.ordinary_forwards, 0);
    }
}

fn stateless_metrics_fixture(full_prefix: bool) -> tempfile::TempDir {
    let root = copied_fixture();
    std::fs::write(root.path().join("prepare.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_prefix_identity" node {input:"ids" output:"prepared" op_type:"Identity"}
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
 output {name:"prepared" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
}"#).unwrap();
    let vector = |target| {
        (0..32)
            .map(|id| {
                if id == target {
                    "float_data:20"
                } else {
                    "float_data:-20"
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let (hello, world, bad) = (vector(4), vector(5), vector(25));
    std::fs::write(root.path().join("stateless.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_prefix_sensitive_decoder"
 initializer {name:"hello" dims:1 dims:1 dims:32 data_type:1 __HELLO__}
 initializer {name:"world" dims:1 dims:1 dims:32 data_type:1 __WORLD__}
 initializer {name:"bad" dims:1 dims:1 dims:32 data_type:1 __BAD__}
 initializer {name:"initial_sum" data_type:1 float_data:15}
 initializer {name:"appended_sum" data_type:1 float_data:19}
 node {input:"ids" output:"ids_f32" op_type:"Cast" attribute {name:"to" i:1 type:INT}}
 node {input:"ids_f32" output:"sum" op_type:"ReduceSum" attribute {name:"keepdims" i:0 type:INT}}
 node {input:"sum" input:"initial_sum" output:"first" op_type:"Equal"}
 node {input:"sum" input:"appended_sum" output:"second" op_type:"Equal"}
 node {input:"first" input:"hello" input:"bad" output:"initial_or_bad" op_type:"Where"}
 node {input:"second" input:"world" input:"initial_or_bad" output:"scores" op_type:"Where"}
 input {name:"ids" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"sequence"}}}}}
 output {name:"scores" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
}
"#.replace("__HELLO__", &hello).replace("__WORLD__", &world).replace("__BAD__", &bad)).unwrap();
    std::fs::write(root.path().join("append.onnx.textproto"),r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_full_prefix_append"
 node {input:"prefix" input:"selected" output:"appended" op_type:"Concat" attribute {name:"axis" i:1 type:INT}}
 input {name:"prefix" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"prefix"}}}}}
 input {name:"selected" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:1}}}}}
 output {name:"appended" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"appended"}}}}}
}"#).unwrap();
    let path = root.path().join("inference_metadata.yaml");
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    metadata["schema_version"] = serde_json::json!("v2");
    let workflow = &mut metadata["pipeline"]["workflow"];
    workflow["effects"] = serde_json::json!({});
    let token = serde_json::json!({"dtype":"int64","shape":[1,"Any"],"batch_layout":{"kind":"request_aligned","axis":0}});
    let mut select = workflow["components"]["select"].clone();
    select["ports"]["inputs"]["logits"]["shape"] = serde_json::json!([1, 1, 32]);
    workflow["components"] = serde_json::json!({"prepare":{"implementation":{"kind":"onnx","artifact":"prepare.onnx.textproto"},"ports":{"inputs":{"ids":token.clone()},"outputs":{"prepared":token.clone()}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}},"decoder":{"implementation":{"kind":"onnx","artifact":"stateless.onnx.textproto"},"ports":{"inputs":{"ids":token.clone()},"outputs":{"scores":{"dtype":"float32","shape":[1,1,32],"batch_layout":{"kind":"request_aligned","axis":0}}},"roles":{"ids":"token_ids","scores":"logits"}},"contract":{"id":"onnx-genai.autoregressive-decode","version":"1.0"}},"select":select});
    workflow["inputs"]["sequence.capacity"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"literal"},"required":false,"default":16});
    workflow["state"]["sequence"] = serde_json::json!({"contract":token.clone(),"class":"semantic","scope":"invocation","initializer":"request.prompt","recurrence":{"kind":"bounded","axis":1,"max":"sequence.capacity"},"management":"workflow"});
    let mut body = vec![
        serde_json::json!({"kind":"invoke","component":"decoder","inputs":{"ids":"sequence"},"outputs":{"scores":"actual.logits"}}),
        serde_json::json!({"kind":"invoke","component":"select","inputs":{"logits":"actual.logits"},"outputs":{"token":"selected.token","active":"next.active"}}),
    ];
    let next = if full_prefix {
        workflow["components"]["append"] = serde_json::json!({"implementation":{"kind":"onnx","artifact":"append.onnx.textproto"},"ports":{"inputs":{"prefix":token.clone(),"selected":{"dtype":"int64","shape":[1,1],"batch_layout":{"kind":"request_aligned","axis":0}}},"outputs":{"appended":token.clone()},"roles":{"appended":"token_ids"}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"input_preparation"}}});
        body.push(serde_json::json!({"kind":"invoke","component":"append","inputs":{"prefix":"sequence","selected":"selected.token"},"outputs":{"appended":"full.next"}}));
        "full.next"
    } else {
        "selected.token"
    };
    body.push(serde_json::json!({"kind":"emit","value":"selected.token","output":"tokens","mode":"append"}));
    workflow["steps"] = serde_json::json!([{"kind":"loop","setup":[{"kind":"invoke","component":"prepare","inputs":{"ids":"request.prompt"},"outputs":{"prepared":"prepared.prompt"}}],"steps":body,"continue_when":"active","max_iterations":"request.limit","termination":"predicate","carried":[{"cell":"active","next":"next.active"},{"cell":"sequence","initial":"prepared.prompt","next":next}]}]);
    std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
    root
}

fn stateless_full_prefix_and_single_token_forgetting_have_distinct_actual_coverage_for_backend(
    backend: EngineDecodeBackend,
) {
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    use std::sync::Arc;
    {
        for full_prefix in [false, true] {
            let root = stateless_metrics_fixture(full_prefix);
            let mut engine = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(!engine.holds_decode_core());
            let metrics = Arc::new(ExecutionMetrics::default());
            let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
            let active = metrics.queued();
            active.start().unwrap();
            let mut input = request(GenerateOptions {
                max_new_tokens: 2,
                ..Default::default()
            });
            input.request.prompt = GeneratePrompt::TokenIds(vec![4, 5, 6]);
            let result = engine.generate_with_pipeline_request(input).unwrap();
            assert_eq!(
                result.token_ids.as_slice(),
                if full_prefix { &[4, 5] } else { &[4, 25] }
            );
            assert_eq!(engine.component_invocations().get("decoder"), Some(&2));
            if backend == EngineDecodeBackend::Native {
                assert_eq!(
                    engine.native_component_run_count(),
                    Some(if full_prefix { 5 } else { 3 })
                );
            }
            let snapshot = metrics.snapshot();
            assert_eq!(snapshot.prompt_tokens, 3);
            assert_eq!(snapshot.predicted_tokens, 2);
            if full_prefix {
                assert_eq!(snapshot.ordinary_forwards, 2);
                assert_eq!(snapshot.maximum_context, 4);
                assert_eq!(snapshot.incomplete_observations, 0);
                assert_eq!(snapshot.unclassified_forwards, 0);
                assert_eq!(snapshot.window_generation_steps, 1);
            } else {
                assert_eq!(snapshot.ordinary_forwards, 1);
                assert_eq!(snapshot.maximum_context, 3);
                assert_eq!(snapshot.unclassified_forwards, 1);
                assert!(snapshot.incomplete_observations > 0);
            }
        }
    }
}

fn real_hidden_or_auxiliary_target_rows_keep_work_without_forging_logical_rate_for_backend(
    backend: EngineDecodeBackend,
) {
    use crate::execution_metrics::{ExecutionMetrics, ExecutionObservation};
    use std::sync::Arc;
    #[derive(Clone, Copy, Debug)]
    enum TargetSource {
        Hidden,
        Auxiliary,
    }
    {
        for source in [TargetSource::Hidden, TargetSource::Auxiliary] {
            let root = stateless_metrics_fixture(true);
            let path = root.path().join("inference_metadata.yaml");
            let mut metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let workflow = &mut metadata["pipeline"]["workflow"];
            let row = serde_json::json!({"dtype":"float32","shape":[1,1,32],"batch_layout":{"kind":"request_aligned","axis":0}});
            match source {
                TargetSource::Hidden => {
                    let graph_path = root.path().join("stateless.onnx.textproto");
                    let mut graph = std::fs::read_to_string(&graph_path).unwrap();
                    let anchor = " input {name:\"ids\"";
                    assert_eq!(graph.matches(anchor).count(), 1);
                    graph = graph.replacen(anchor, &format!(" node {{input:\"scores\" output:\"hidden_scores\" op_type:\"Identity\"}}\n{anchor}"),1);
                    let end = graph.rfind('}').unwrap();
                    graph.insert_str(end, r#" output {name:"hidden_scores" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
"#);
                    std::fs::write(graph_path, graph).unwrap();
                    workflow["components"]["decoder"]["ports"]["outputs"]["hidden_scores"] =
                        row.clone();
                    workflow["components"]["decoder"]["ports"]["roles"]["hidden_scores"] =
                        serde_json::json!("hidden_states");
                    workflow["steps"][0]["steps"][0]["outputs"]["hidden_scores"] =
                        serde_json::json!("target.hidden");
                    workflow["steps"][0]["steps"][1]["inputs"]["logits"] =
                        serde_json::json!("target.hidden");
                }
                TargetSource::Auxiliary => {
                    std::fs::write(root.path().join("target_adapter.onnx.textproto"), r#"ir_version:10
opset_import {domain:"" version:17}
graph {name:"actual_post_decoder_target_adapter"
 node {input:"x" output:"y" op_type:"Identity"}
 input {name:"x" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
 output {name:"y" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:32}}}}}
}"#).unwrap();
                    workflow["components"]["target_adapter"] = serde_json::json!({"implementation":{"kind":"onnx","artifact":"target_adapter.onnx.textproto"},"ports":{"inputs":{"x":row.clone()},"outputs":{"y":row}},"contract":{"id":"onnx-genai.auxiliary-compute","version":"1.0","parameters":{"purpose":"feature_encoding"}}});
                    workflow["steps"][0]["steps"].as_array_mut().unwrap().insert(1,serde_json::json!({"kind":"invoke","component":"target_adapter","inputs":{"x":"actual.logits"},"outputs":{"y":"target.transformed"}}));
                    workflow["steps"][0]["steps"][2]["inputs"]["logits"] =
                        serde_json::json!("target.transformed");
                }
            }
            std::fs::write(path, serde_json::to_vec(&metadata).unwrap()).unwrap();
            let mut engine = Engine::from_dir(
                root.path(),
                EngineConfig {
                    decode_backend: backend,
                    native_device: Some(crate::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(!engine.holds_decode_core());
            assert!(engine.supports_runtime_sampling());
            let metrics = Arc::new(ExecutionMetrics::default());
            let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
            let active = metrics.queued();
            active.start().unwrap();
            let mut input = request(GenerateOptions {
                max_new_tokens: 2,
                ..Default::default()
            });
            input.request.prompt = GeneratePrompt::TokenIds(vec![4, 5, 6]);
            let result = engine.generate_with_pipeline_request(input).unwrap();
            assert_eq!(
                result.token_ids.as_slice(),
                [4, 5],
                "{backend:?}, {source:?}"
            );
            assert_eq!(engine.component_invocations().get("decoder"), Some(&2));
            assert_eq!(
                engine
                    .component_invocations()
                    .get("target_adapter")
                    .copied(),
                matches!(source, TargetSource::Auxiliary).then_some(2)
            );
            if backend == EngineDecodeBackend::Native {
                assert_eq!(
                    engine.native_component_run_count(),
                    Some(if matches!(source, TargetSource::Auxiliary) {
                        7
                    } else {
                        5
                    })
                );
            }
            let snapshot = metrics.snapshot();
            assert_eq!(snapshot.ordinary_forwards, 2);
            assert_eq!(snapshot.prompt_tokens, 3);
            assert_eq!(snapshot.maximum_context, 4);
            assert_eq!(snapshot.predicted_tokens, 2);
            assert_eq!(snapshot.unclassified_forwards, 0);
            assert!(
                snapshot.incomplete_observations > 0,
                "a hidden/aux row is not a proved target despite byte-identical output"
            );
            assert!(
                snapshot.predicted_ns > 0 && snapshot.window_generation_ns > 0,
                "completed known decoder work must survive taint"
            );
            assert_eq!(
                snapshot.window_generation_steps, 0,
                "no logical-rate output step may be forged for an unproved target row"
            );
        }
    }
}

fn graph_owned_sampler_runs_its_authored_graph_and_refuses_rust_masks_before_admission_for_backend(
    backend: EngineDecodeBackend,
) {
    {
        let scratch = tempfile::tempdir().unwrap();
        for entry in std::fs::read_dir(fixture()).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), scratch.path().join(entry.file_name())).unwrap();
        }
        let path = scratch.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        // An unused declaration is not a selection authority and must not
        // change real graph-owned execution or advertise Rust sampler support.
        metadata["pipeline"]["workflow"]["components"]["unused_binding"] =
            metadata["pipeline"]["workflow"]["components"]["select"].clone();
        let sampler = &mut metadata["pipeline"]["workflow"]["components"]["select"];
        sampler.as_object_mut().unwrap().remove("contract");
        sampler["implementation"] =
            serde_json::json!({"kind":"onnx","artifact":"sampler.onnx.textproto"});
        metadata["pipeline"]["workflow"]["inputs"]["request.offset"] = serde_json::json!({"contract":{"dtype":"int64","shape":[1,1]},"role":{"kind":"opaque"},"source":{"kind":"application","name":"offset"},"required":false,"default":0});
        metadata["pipeline"]["workflow"]["components"]["select"]["ports"]["inputs"]["offset"] =
            serde_json::json!({"dtype":"int64","shape":[1,1]});
        metadata["pipeline"]["workflow"]["steps"][1]["steps"][1]["inputs"]["offset"] =
            serde_json::json!("request.offset");
        std::fs::write(path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
        write_graph_sampler(scratch.path());
        let sampler_path = scratch.path().join("sampler.onnx.textproto");
        let graph = std::fs::read_to_string(&sampler_path).unwrap();
        assert_eq!(
            graph.matches("input: \"logits\" output: \"token\"").count(),
            1
        );
        let graph=graph.replace("input: \"logits\" output: \"token\"","input: \"logits\" output: \"base_token\"")
                .replace(" node {output: \"active\"", " node {input: \"base_token\" input: \"offset\" output: \"token\" op_type: \"Add\"}\n node {output: \"active\"")
                .replace(" input {name: \"logits\"", " input {name: \"offset\" type {tensor_type {elem_type: 7 shape {dim {dim_value: 1} dim {dim_value: 1}}}}}\n input {name: \"logits\"");
        std::fs::write(sampler_path, graph).unwrap();

        let mut engine = Engine::from_dir(
            scratch.path(),
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap();
        let metrics = std::sync::Arc::new(crate::execution_metrics::ExecutionMetrics::default());
        let _worker = crate::execution_metrics::ExecutionObservation::Enabled(
            std::sync::Arc::clone(&metrics),
        )
        .enter_worker();
        let active = metrics.queued();
        active.start().unwrap();
        assert!(!engine.supports_runtime_sampling());
        assert_eq!(
            engine
                .generate_with_pipeline_request(
                    request(GenerateOptions {
                        max_new_tokens: 1,
                        ..Default::default()
                    })
                    .with_session_id("raw-decoder")
                )
                .unwrap()
                .token_ids
                .as_slice(),
            [4]
        );
        assert!(
            metrics.snapshot().incomplete_observations > 0,
            "actual graph-owned selection cannot be a complete canonical generation observation"
        );
        assert!(
            metrics.snapshot().unclassified_forwards > 0,
            "the authored ONNX sampler really executed without a logical decoder contract"
        );
        let before = engine.component_invocations();
        let mut admitted = false;
        let error = engine
            .generate_with_pipeline_callbacks(
                request(GenerateOptions {
                    max_new_tokens: 1,
                    constraint: Some(GenerateConstraint::Regex {
                        pattern: "world".into(),
                        prefix: String::new(),
                    }),
                    ..Default::default()
                }),
                Some(&mut || admitted = true),
                None,
            )
            .unwrap_err();
        assert!(!admitted);
        assert_eq!(engine.component_invocations(), before);
        assert!(
            matches!(
                crate::package_execution_error(&error),
                Some(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                    reason: crate::RuntimeSamplingUnavailableReason::GraphOwnedSampler,
                    ..
                })
            ),
            "{error:#}"
        );
        assert_eq!(
            engine
                .generate_with_pipeline_request(request(GenerateOptions {
                    max_new_tokens: 1,
                    ..Default::default()
                }))
                .unwrap()
                .token_ids
                .as_slice(),
            [4]
        );
        let mut admitted = false;
        let mut outputs = 0;
        let bad = request(GenerateOptions {
            greedy: true,
            max_new_tokens: 1,
            ..Default::default()
        })
        .with_session_id("raw-decoder")
        .with_input(
            "request.offset",
            Value::from_slice_i64(&[64], &[1, 1]).unwrap(),
        );
        let error = engine
            .generate_with_pipeline_callbacks(
                bad,
                Some(&mut || admitted = true),
                Some(&mut |_| {
                    outputs += 1;
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            admitted && outputs == 0,
            "actual graph-owned token/decoder error must remain transactional: {error:#}"
        );
        assert!(
            format!("{error:#}").contains("68"),
            "actual ArgMax+offset result must retain its invalid-token cause: {error:#}"
        );
        assert_eq!(
            engine.workflow_session_effect_cursor("raw-decoder", "model_effect"),
            Some(1)
        );
        assert_eq!(
            engine
                .generate_with_pipeline_request(
                    request(GenerateOptions {
                        greedy: true,
                        max_new_tokens: 1,
                        ..Default::default()
                    })
                    .with_session_id("raw-decoder")
                )
                .unwrap()
                .token_ids
                .as_slice(),
            [4]
        );
        assert_eq!(
            engine.workflow_session_effect_cursor("raw-decoder", "model_effect"),
            Some(2)
        );
        drop(engine);
        metadata["package"]
            .as_object_mut()
            .unwrap()
            .remove("tokenizer");
        std::fs::remove_file(scratch.path().join("tokenizer.json")).unwrap();
        std::fs::write(
            scratch.path().join("inference_metadata.yaml"),
            serde_json::to_vec_pretty(&metadata).unwrap(),
        )
        .unwrap();
        let mut numeric = Engine::from_dir(
            scratch.path(),
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!numeric.supports_runtime_sampling());
        let result = numeric
            .generate_with_pipeline_request(request(GenerateOptions {
                greedy: true,
                max_new_tokens: 1,
                ..Default::default()
            }))
            .unwrap();
        assert_eq!(result.token_ids.as_slice(), [4]);
        assert!(
            result.text.is_empty(),
            "unused binding must not impose a tokenizer on a real numeric graph-owned profile"
        );
    }
}

#[test]
fn native_interpreted_policy_executes_after_real_ort_load_refusal_in_fresh_process() {
    const CHILD: &str = "NXRT_HOSTED_POLICY_NO_ORT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        struct ChildOwner(std::process::Child);
        impl Drop for ChildOwner {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let logs = tempfile::tempdir().unwrap();
        let stdout = logs.path().join("stdout");
        let stderr = logs.path().join("stderr");
        let missing = logs.path().join("absent-onnxruntime-library");
        let mut child=ChildOwner(std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","pipeline::token_policy::tests::native_interpreted_policy_executes_after_real_ort_load_refusal_in_fresh_process","--nocapture","--test-threads=1"])
                .env(CHILD,"1").env("NXRT_ORT_LIB",missing).env_remove("NXRT_ORT_LIB_DIR").env_remove("NXRT_ORT_LIB_DIR")
                .stdout(std::fs::File::create(&stdout).unwrap()).stderr(std::fs::File::create(&stderr).unwrap()).spawn().unwrap());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let status = loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                break status;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "Native interpreted child exceeded deadline; owner will kill and reap"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        let out = std::fs::read_to_string(stdout).unwrap();
        let err = std::fs::read_to_string(stderr).unwrap();
        assert!(status.success(), "fresh-process stdout={out} stderr={err}");
        assert!(
            out.contains("test result: ok. 1 passed; 0 failed; 0 ignored"),
            "{out}"
        );
        assert!(
            out.contains("actual ORT refusal and Native interpreted token mask verified"),
            "{out}"
        );
        return;
    }
    let error = Engine::from_dir(
        &fixture(),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Ort,
            ..Default::default()
        },
    )
    .err()
    .expect("explicit ORT must fail in fresh invalid-library process");
    let message = format!("{error:#}");
    assert!(
        message.contains("NXRT_ORT_LIB") && message.contains("absent-onnxruntime-library"),
        "{message}"
    );
    let mut engine = engine(EngineDecodeBackend::Native);
    let result = engine
        .generate_with_pipeline_request(request(GenerateOptions {
            max_new_tokens: 1,
            constraint: Some(GenerateConstraint::Regex {
                pattern: "world".into(),
                prefix: String::new(),
            }),
            ..Default::default()
        }))
        .unwrap();
    assert_eq!(result.token_ids.as_slice(), [5]);
    assert_eq!(engine.component_invocations().get("target"), Some(&1));
    println!("actual ORT refusal and Native interpreted token mask verified");
}

fn declared_selection_abi_requires_host_and_tokenizer_even_without_request_controls_for_backend(
    backend: EngineDecodeBackend,
) {
    let tokenizer = Tokenizer::from_file(fixture().join("tokenizer.json")).unwrap();
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture().join("inference_metadata.yaml")).unwrap())
            .unwrap();
    let workflow: WorkflowSpec =
        serde_json::from_value(metadata["pipeline"]["workflow"].clone()).unwrap();
    // This is a typed capability negative, not execution on an absent GPU.
    let error = admit_policy_abi(&workflow, Some(&tokenizer), || {
        Ok(super::super::device_ops::Residency::Cuda(0))
    })
    .err()
    .expect("declared Host ABI must refuse off-Host ownership without looking at request masks");
    assert!(
        matches!(
            crate::package_execution_error(&error),
            Some(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                reason: crate::RuntimeSamplingUnavailableReason::NoHostLogitsBoundary,
                ..
            })
        ),
        "{error:#}"
    );
    let mut provisional = workflow.clone();
    provisional.publication_mode = nxrt_metadata::WorkflowPublicationMode::ProvisionalRevisions;
    let error = admit_policy_abi(&provisional, Some(&tokenizer), || {
        Ok(super::super::device_ops::Residency::Host)
    })
    .err()
    .expect("known unsupported publication ABI must fail before admission");
    assert!(format!("{error:#}").contains("commit_only"), "{error:#}");
    {
        let root = copied_fixture();
        let path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        metadata["package"]
            .as_object_mut()
            .unwrap()
            .remove("tokenizer");
        std::fs::remove_file(root.path().join("tokenizer.json")).unwrap();
        std::fs::write(path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
        let mut engine = Engine::from_dir(
            root.path(),
            EngineConfig {
                decode_backend: backend,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap();
        let mut admitted = false;
        let mut outputs = 0;
        let error = engine
            .generate_with_pipeline_callbacks(
                request(GenerateOptions {
                    greedy: true,
                    max_new_tokens: 1,
                    ..Default::default()
                }),
                Some(&mut || admitted = true),
                Some(&mut |_| {
                    outputs += 1;
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            !admitted && outputs == 0,
            "default greedy must reject its impossible binding before first frame: {error:#}"
        );
        assert!(engine.component_invocations().is_empty());
        assert!(
            matches!(
                crate::package_execution_error(&error),
                Some(crate::PackageExecutionError::RuntimeSamplingUnavailable {
                    reason: crate::RuntimeSamplingUnavailableReason::MissingTokenizer,
                    ..
                })
            ),
            "{error:#}"
        );
    }
}

fn output_domain_tokenizer(input_only_id: u32) -> (tempfile::TempDir, Tokenizer) {
    use serde_json::json;
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("tokenizer.json");
    let mut vocab = json!({"[UNK]":0,"x":1,"y":2,"[EOS]":3,"a":4,"z":5,"w":6});
    vocab["b"] = json!(input_only_id);
    let value = json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[{"id":3,"content":"[EOS]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
            "decoder":{"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"String":"ab"},"content":"7"}]},
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}});
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let tokenizer = Tokenizer::from_file(path).unwrap();
    (root, tokenizer)
}

fn multiple_policy_vocabularies_and_dynamic_provider_width_preserve_one_authority_for_backend(
    backend: EngineDecodeBackend,
) {
    use serde_json::json;
    {
        // Alphabetical order differs from execution order. Both actual
        // selections share the same tokenizer and accepted-prefix cursor.
        let root = copied_fixture();
        let path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let workflow = &mut metadata["pipeline"]["workflow"];
        workflow["components"]["a_second"] = workflow["components"]["select"].clone();
        let body = workflow["steps"][1]["steps"].as_array_mut().unwrap();
        body.push(json!({"kind":"invoke","component":"a_second","inputs":{"logits":"actual.logits"},"outputs":{"token":"second.token","active":"second.active"}}));
        body.push(json!({"kind":"emit","value":"second.token","output":"tokens","mode":"append"}));
        workflow["steps"][1]["carried"][0]["next"] = json!("second.active");
        std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
        let mut config = EngineConfig {
            decode_backend: backend,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        config.scheduler.max_total_tokens = 4;
        config.scheduler.max_batch_size = 1;
        let mut engine = Engine::from_dir(root.path(), config.clone()).unwrap();
        let result = engine
            .generate_with_pipeline_request(request(GenerateOptions {
                greedy: true,
                max_new_tokens: 2,
                constraint: Some(GenerateConstraint::Regex {
                    pattern: "world world".into(),
                    prefix: String::new(),
                }),
                ..Default::default()
            }))
            .unwrap();
        assert_eq!(result.token_ids.as_slice(), [5, 5]);
        assert_eq!(&*result.text, "world world");
        assert_eq!(
            engine.component_invocations().get("target"),
            Some(&1),
            "two declared selections must not fabricate a second decoder forward"
        );
        drop(engine);
        // Input-only tokenizer IDs do not enlarge an explicitly fixed
        // model output head. Coverage is a prefix, not equality of counts.
        let extra = copied_fixture();
        let extra_path = extra.path().join("inference_metadata.yaml");
        let mut extra_metadata = metadata.clone();
        extra_metadata["package"]["tokenizer"]["vocab_size"] = json!(33);
        let token_path = extra.path().join("tokenizer.json");
        let mut tokens: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&token_path).unwrap()).unwrap();
        tokens["model"]["vocab"]["input-only"] = json!(32);
        std::fs::write(&token_path, serde_json::to_vec_pretty(&tokens).unwrap()).unwrap();
        std::fs::write(
            extra_path,
            serde_json::to_vec_pretty(&extra_metadata).unwrap(),
        )
        .unwrap();
        let tokenizer = Tokenizer::from_file(token_path).unwrap();
        assert_eq!(tokenizer_vocabulary(&tokenizer).unwrap(), 33);
        let mut extra_engine = Engine::from_dir(extra.path(), config.clone()).unwrap();
        let result = extra_engine
            .generate_with_pipeline_request(request(GenerateOptions {
                greedy: true,
                max_new_tokens: 2,
                constraint: Some(GenerateConstraint::Regex {
                    pattern: "world world".into(),
                    prefix: String::new(),
                }),
                ..Default::default()
            }))
            .unwrap();
        assert_eq!(result.token_ids.as_slice(), [5, 5]);
        assert_eq!(&*result.text, "world world");
        drop(extra_engine);
        let mut duplicate = metadata.clone();
        duplicate["pipeline"]["workflow"]["inputs"]["request.duplicate"] = json!({"contract":{"dtype":"bool","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"application","name":"duplicate"},"required":false,"default":false});
        duplicate["pipeline"]["workflow"]["outputs"]["tokens"]["contract"]["batch_layout"] =
            json!({"kind":"request_aligned","axis":0});
        duplicate["pipeline"]["workflow"]["steps"][1]["steps"].as_array_mut().unwrap().push(json!({"kind":"emit","value":"selected.token","output":"tokens","mode":"append","when":"request.duplicate"}));
        std::fs::write(&path, serde_json::to_vec_pretty(&duplicate).unwrap()).unwrap();
        let mut duplicate_engine = Engine::from_dir(root.path(), config.clone()).unwrap();
        let duplicate_request = |enabled| {
            request(GenerateOptions {
                greedy: true,
                max_new_tokens: 2,
                constraint: Some(GenerateConstraint::Regex {
                    pattern: "world world".into(),
                    prefix: String::new(),
                }),
                ..Default::default()
            })
            .with_session_id("duplicate-session")
            .with_input(
                "request.duplicate",
                Value::from_raw_bytes(vec![u8::from(enabled)], &[1], DataType::Bool).unwrap(),
            )
        };
        assert_eq!(
            duplicate_engine
                .generate_with_pipeline_request(duplicate_request(false))
                .unwrap()
                .token_ids
                .as_slice(),
            [5, 5]
        );
        assert_eq!(
            duplicate_engine.workflow_session_effect_cursor("duplicate-session", "model_effect"),
            Some(1)
        );
        let mut output = 0;
        let error = duplicate_engine
            .generate_with_pipeline_callbacks(
                duplicate_request(true),
                None,
                Some(&mut |_| {
                    output += 1;
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("must be the same stream"),
            "{error:#}"
        );
        assert_eq!(output, 0);
        assert_eq!(
            duplicate_engine.workflow_session_effect_cursor("duplicate-session", "model_effect"),
            Some(1),
            "stream mismatch must be detected before semantic effect commit"
        );
        assert_eq!(
            duplicate_engine
                .generate_with_pipeline_request(duplicate_request(false))
                .unwrap()
                .token_ids
                .as_slice(),
            [5, 5]
        );
        assert_eq!(
            duplicate_engine.workflow_session_effect_cursor("duplicate-session", "model_effect"),
            Some(2)
        );
        drop(duplicate_engine);
        // A genuinely separate provider emits the conflicting width. Its
        // edge is internally valid; the shared selection ABI is not.
        metadata["pipeline"]["workflow"]["components"]["a_second"]["ports"]["inputs"]["logits"]["shape"] =
            json!([1, 64]);
        metadata["pipeline"]["workflow"]["components"]["other_target"] = json!({"implementation":{"kind":"onnx","artifact":"other.onnx.textproto"},"ports":{"inputs":{},"outputs":{"logits":{"dtype":"float32","shape":[1,64]}}}});
        let body = metadata["pipeline"]["workflow"]["steps"][1]["steps"]
            .as_array_mut()
            .unwrap();
        body.insert(3,json!({"kind":"invoke","component":"other_target","inputs":{},"outputs":{"logits":"other.logits"}}));
        body[4]["inputs"]["logits"] = json!("other.logits");
        let data = (0..64)
            .map(|_| "float_data: 0")
            .collect::<Vec<_>>()
            .join(" ");
        std::fs::write(root.path().join("other.onnx.textproto"),format!(r#"ir_version: 10
opset_import {{domain: "" version: 21}}
graph {{name: "explicit_other_vocabulary"
 node {{output: "logits" op_type: "Constant" attribute {{name: "value" type: TENSOR t {{data_type: 1 dims: 1 dims: 64 {data}}}}}}}
 output {{name: "logits" type {{tensor_type {{elem_type: 1 shape {{dim {{dim_value: 1}} dim {{dim_value: 64}}}}}}}}}}
}}
"#)).unwrap();
        metadata["package"]["tokenizer"]["vocab_size"] = json!(64);
        let tokenizer_path = root.path().join("tokenizer.json");
        let mut tokens: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&tokenizer_path).unwrap()).unwrap();
        for id in 32..64 {
            tokens["model"]["vocab"][format!("extra-{id}")] = json!(id);
        }
        std::fs::write(tokenizer_path, serde_json::to_vec_pretty(&tokens).unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
        let mut engine = Engine::from_dir(root.path(), config.clone()).unwrap();
        let mut admitted = false;
        let error = engine
            .generate_with_pipeline_callbacks(
                request(GenerateOptions {
                    greedy: true,
                    max_new_tokens: 2,
                    ..Default::default()
                }),
                Some(&mut || admitted = true),
                None,
            )
            .unwrap_err();
        assert!(
            !admitted && engine.component_invocations().is_empty(),
            "fixed vocab conflict must fail before prepare/admission/nodes: {error:#}"
        );
        assert!(
            format!("{error:#}").contains("fixed vocabulary conflict")
                && format!("{error:#}").contains("'a_second'=64")
                && format!("{error:#}").contains("'select'=32"),
            "{error:#}"
        );
        // Dynamic signatures admit the known tokenizer, then validate each
        // actual provider row while its effects and output are provisional.
        let dynamic = copied_fixture();
        let path = dynamic.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        fn loosen(value: &mut serde_json::Value) {
            if let Some(object) = value.as_object_mut() {
                if object.get("dtype").and_then(|v| v.as_str()) == Some("float32")
                    && object.get("shape") == Some(&serde_json::json!([1, 32]))
                {
                    object.insert("shape".into(), serde_json::json!([1, "Any"]));
                }
                for child in object.values_mut() {
                    loosen(child);
                }
            } else if let Some(array) = value.as_array_mut() {
                for child in array {
                    loosen(child);
                }
            }
        }
        loosen(&mut metadata);
        std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
        let model = dynamic.path().join("negate.onnx.textproto");
        let text = std::fs::read_to_string(&model).unwrap();
        // Edit the declared ONNX port types, independently of TextFormat
        // layout and inferred IR facts. Preserve all other protobuf fields.
        use nxrt_ir::onnx::{tensor_shape_proto::dimension, type_proto};
        let mut authored = onnx_std::textproto::from_textproto(&text)
            .unwrap()
            .to_proto()
            .unwrap();
        let graph = authored.graph.as_mut().unwrap();
        assert_eq!(graph.input.len(), 1);
        assert_eq!(graph.output.len(), 1);
        for value in graph.input.iter_mut().chain(&mut graph.output) {
            let Some(type_proto::Value::TensorType(tensor)) =
                value.r#type.as_mut().unwrap().value.as_mut()
            else {
                panic!("Neg policy ports must be tensors")
            };
            let shape = tensor.shape.as_mut().unwrap();
            assert_eq!(shape.dim.len(), 2);
            assert_eq!(shape.dim[0].value, Some(dimension::Value::DimValue(1)));
            assert_eq!(shape.dim[1].value, Some(dimension::Value::DimValue(32)));
            shape.dim[1].value = Some(dimension::Value::DimParam("vocabulary".into()));
        }
        let authored = onnx_std::Model::from_proto(authored).unwrap();
        std::fs::write(model, onnx_std::textproto::to_textproto(&authored).unwrap()).unwrap();
        let mut engine = Engine::from_dir(dynamic.path(), config).unwrap();
        let options = GenerateOptions {
            greedy: true,
            max_new_tokens: 1,
            ..Default::default()
        };
        assert_eq!(
            engine
                .generate_with_pipeline_request(
                    request(options.clone()).with_session_id("width-session")
                )
                .unwrap()
                .token_ids
                .as_slice(),
            [4]
        );
        assert_eq!(
            engine.workflow_session_effect_cursor("width-session", "model_effect"),
            Some(1)
        );
        let mut smaller = vec![-20.; 16];
        smaller[4] = 20.;
        let small = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![4]),
            options: options.clone(),
        })
        .with_input(
            "request.media",
            Value::from_slice_f32(&smaller, &[1, 16]).unwrap(),
        )
        .with_session_id("width-session");
        assert_eq!(
            engine
                .generate_with_pipeline_request(small)
                .unwrap()
                .token_ids
                .as_slice(),
            [4]
        );
        assert_eq!(
            engine.workflow_session_effect_cursor("width-session", "model_effect"),
            Some(2)
        );
        let saw = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = saw.clone();
        let control = super::super::GenerationControl::new().with_checkpoint(move |boundary| {
            if boundary == super::super::GenerationBoundary::AfterDecoderForward {
                count.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            }
            Ok(())
        });
        let bad = PipelineGenerateRequest::new(GenerateRequest {
            prompt: GeneratePrompt::TokenIds(vec![4]),
            options: options.clone(),
        })
        .with_input(
            "request.media",
            Value::from_slice_f32(&[1.; 64], &[1, 64]).unwrap(),
        )
        .with_session_id("width-session")
        .with_generation_control(control);
        let mut admitted = false;
        let mut output = 0;
        let error = engine
            .generate_with_pipeline_callbacks(
                bad,
                Some(&mut || admitted = true),
                Some(&mut |_| {
                    output += 1;
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(
            admitted && saw.load(std::sync::atomic::Ordering::Acquire) == 1,
            "dynamic bad row must be an actual provider result, not a preflight fake: {error:#}"
        );
        assert_eq!(output, 0);
        assert!(
            format!("{error:#}").contains("vocabulary 64")
                && format!("{error:#}").contains("admitted dynamic output bound 32"),
            "{error:#}"
        );
        assert_eq!(
            engine.workflow_session_effect_cursor("width-session", "model_effect"),
            Some(2),
            "bad actual row must not commit state/effect/output"
        );
        assert_eq!(
            engine
                .generate_with_pipeline_request(request(options).with_session_id("width-session"))
                .unwrap()
                .token_ids
                .as_slice(),
            [4]
        );
        assert_eq!(
            engine.workflow_session_effect_cursor("width-session", "model_effect"),
            Some(3),
            "same owner and quota must retry after the aborted provider row"
        );
    }
}

fn mixed_selection_branches_refuse_early_and_owned_branches_execute_both_paths_for_backend(
    backend: EngineDecodeBackend,
) {
    use serde_json::json;
    {
        let root = copied_fixture();
        let path = root.path().join("inference_metadata.yaml");
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let workflow = &mut metadata["pipeline"]["workflow"];
        workflow["components"]["other_select"] = workflow["components"]["select"].clone();
        workflow["inputs"]["request.branch"] = json!({"contract":{"dtype":"bool","shape":[1]},"role":{"kind":"opaque"},"source":{"kind":"application","name":"branch"},"required":false,"default":true});
        let branch = |component: &str, prefix: &str| json!({"kind":"sequence","steps":[{"kind":"invoke","component":component,"inputs":{"logits":"actual.logits"},"outputs":{"token":format!("{prefix}.token"),"active":format!("{prefix}.active")}},{"kind":"emit","value":format!("{prefix}.token"),"output":"tokens","mode":"append"}]});
        let target = workflow["steps"][1]["steps"][0].clone();
        workflow["steps"][1]["steps"] = json!([target,{"kind":"branch","predicate":"request.branch","cases":{"true":branch("select","yes")},"default":branch("other_select","no"),"outputs":{"joined.active":{"cases":{"true":"yes.active"},"default":"no.active"}}}]);
        workflow["steps"][1]["carried"][0]["next"] = json!("joined.active");
        std::fs::write(&path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
        let config = EngineConfig {
            decode_backend: backend,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        };
        let mut engine = Engine::from_dir(root.path(), config.clone()).unwrap();
        for flag in [true, false] {
            let mut input = request(GenerateOptions {
                greedy: true,
                max_new_tokens: 1,
                constraint: Some(GenerateConstraint::Regex {
                    pattern: "world".into(),
                    prefix: String::new(),
                }),
                ..Default::default()
            });
            input = input.with_input(
                "request.branch",
                Value::from_raw_bytes(vec![u8::from(flag)], &[1], DataType::Bool).unwrap(),
            );
            let result = engine.generate_with_pipeline_request(input).unwrap();
            assert_eq!(result.token_ids.as_slice(), [5]);
            assert_eq!(&*result.text, "world");
        }
        drop(engine);
        let component = &mut metadata["pipeline"]["workflow"]["components"]["other_select"];
        component.as_object_mut().unwrap().remove("contract");
        component["implementation"] = json!({"kind":"onnx","artifact":"sampler.onnx.textproto"});
        write_graph_sampler(root.path());
        std::fs::write(path, serde_json::to_vec_pretty(&metadata).unwrap()).unwrap();
        let mut engine = Engine::from_dir(root.path(), config).unwrap();
        assert!(!engine.supports_runtime_sampling());
        for flag in [true, false] {
            let input = request(GenerateOptions {
                greedy: true,
                max_new_tokens: 1,
                ..Default::default()
            })
            .with_input(
                "request.branch",
                Value::from_raw_bytes(vec![u8::from(flag)], &[1], DataType::Bool).unwrap(),
            );
            let mut admitted = false;
            let mut output = 0;
            let error = engine
                .generate_with_pipeline_callbacks(
                    input,
                    Some(&mut || admitted = true),
                    Some(&mut |_| {
                        output += 1;
                        Ok(())
                    }),
                )
                .unwrap_err();
            assert!(
                !admitted && output == 0 && engine.component_invocations().is_empty(),
                "mixed final-selection ownership must reject even default greedy before any branch executes: {error:#}"
            );
            assert!(format!("{error:#}").contains("mixed-branch"), "{error:#}");
        }
    }
}

mod bindings;
mod branches;
mod sampling;
mod selection;
mod tokenization;
