use super::*;

#[path = "tests/amd_dense_coverage.rs"]
mod amd_dense_coverage;

#[path = "tests/native_delta.rs"]
mod native_delta;

fn native_semantic_prefix_key(
    native: &crate::native_decode::NativeDecodeSession,
    scope: Option<crate::PrefixCacheScope>,
    prefix: &[TokenId],
) -> Vec<TokenId> {
    let mut words = Default::default();
    [
        NativePrefixSnapshot::key_header(native, scope, &mut words),
        prefix,
    ]
    .concat()
}

use crate::ProcessorChain;
use std::path::Path;
use std::path::PathBuf;

fn assert_decoder_cancellation_preserves_session(
    make_engine: impl Fn() -> anyhow::Result<Engine>,
    cancel_before_commit: bool,
) -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationCancelled, GenerationControl};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut engine = make_engine()?;
    let session = engine.create_session()?;
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 1;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    engine.generate_in_session(session, request.clone())?;
    let baseline = engine.session_token_count(session)?;
    let native_baseline = engine.native_sessions.get(&session).map(|state| {
        (
            state.tokens.clone(),
            state.last_access,
            engine.native_access_counter,
        )
    });
    request.options.max_new_tokens = 4;
    let forwards = Arc::new(AtomicUsize::new(0));
    let observed = forwards.clone();
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::AfterDecoderForward {
            let count = observed.fetch_add(1, Ordering::SeqCst) + 1;
            if !cancel_before_commit && count == 2 {
                assert!(cancellation.cancel());
            }
        }
        if cancel_before_commit && boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    let mut published = Vec::new();
    let error = engine
        .generate_in_session_with_control_callbacks(
            session,
            request.clone(),
            control,
            None,
            Some(&mut |token| {
                published.push(token.token_id);
                Ok(())
            }),
        )
        .expect_err("request cancellation must abort before semantic commit");
    let expected_boundary = if cancel_before_commit {
        GenerationBoundary::BeforeSemanticCommit
    } else {
        GenerationBoundary::AfterDecoderForward
    };
    assert_eq!(
        error
            .downcast_ref::<GenerationCancelled>()
            .map(|error| error.boundary),
        Some(expected_boundary),
        "{error:#}"
    );
    assert_eq!(
        forwards.load(Ordering::SeqCst),
        if cancel_before_commit { 4 } else { 2 }
    );
    assert!(
        published.is_empty(),
        "aborted tokens must never reach the transport"
    );
    assert_eq!(engine.session_token_count(session)?, baseline);
    assert_eq!(
        engine.native_sessions.get(&session).map(|state| (
            state.tokens.clone(),
            state.last_access,
            engine.native_access_counter
        )),
        native_baseline,
        "cancelled native turns must preserve both token history and LRU stamps"
    );
    assert_eq!(engine.scheduler.running_count(), 0);
    let actual = engine.generate_in_session(session, request.clone())?;
    let mut independent = make_engine()?;
    let expected_session = independent.create_session()?;
    let mut warm = request.clone();
    warm.options.max_new_tokens = 1;
    independent.generate_in_session(expected_session, warm)?;
    let expected = independent.generate_in_session(expected_session, request)?;
    assert_eq!(
        actual.token_ids, expected.token_ids,
        "retry must start from the committed baseline"
    );
    Ok(())
}

fn tiny_native_cold_engine() -> anyhow::Result<Engine> {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..EngineConfig::default()
        },
    )
}

#[cfg(feature = "native-cuda")]
#[test]
fn explicit_native_cuda_engine_rejects_missing_plugin() -> anyhow::Result<()> {
    const CHILD: &str = "NXRT_TEST_EXPLICIT_NATIVE_CUDA_MISSING_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let directory = tempfile::tempdir()?;
        let result = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                concat!(
                    module_path!(),
                    "::explicit_native_cuda_engine_rejects_missing_plugin"
                )
                .strip_prefix("nxrt_engine::")
                .expect("Engine libtest path"),
            ])
            .env(CHILD, "1")
            .env(
                nxrt_session::plugin_interop::cuda::CUDA_EP_LIB_ENV,
                directory.path().join("missing-native-cuda-plugin"),
            )
            .output()?;
        assert!(
            result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        return Ok(());
    }
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let Err(error) = Engine::from_dir(
        &fixture,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
            ..Default::default()
        },
    ) else {
        anyhow::bail!("explicit Native CUDA loaded with a missing plugin");
    };
    let message = format!("{error:#}");
    assert!(message.contains("missing-native-cuda-plugin"), "{message}");
    assert!(message.contains("no fallback was performed"), "{message}");
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn check_resident_named_turn(growing: bool) -> anyhow::Result<()> {
    let mut engine = tiny_native_cold_engine()?;
    let (_directory, decoder) =
        crate::native_decode::resident::fixture_decoder(engine.resources(), growing)?;
    {
        let session = decoder.inference_session();
        let plan = session.heterogeneous_plan().expect("one decoder region");
        assert_eq!(plan.partitions.len(), 1);
        assert_eq!(
            plan.partitions[0].device,
            nxrt_ir::DeviceId::new(nxrt_ir::DeviceType::Custom(42), 7)
        );
        assert_eq!(plan.partitions[0].nodes.len(), session.graph().num_nodes());
        assert!(plan.transfers.is_empty());
    }
    engine.native_session = Some(decoder);
    exercise_resident_named_turn(&mut engine, growing)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn exercise_resident_named_turn(engine: &mut Engine, growing: bool) -> anyhow::Result<()> {
    let owner = engine.create_session()?;
    let other = engine.create_session()?;
    let request = |token| {
        let mut request = GenerateRequest::new(vec![token]);
        request.options.max_new_tokens = 1;
        request.options.temperature = 0.0;
        request.options.stop_on_eos = false;
        request
    };
    let first = engine.generate_in_session(owner, request(7))?;
    assert_eq!(first.token_ids, [0]);
    assert_eq!(first.retained_cache_tokens, 1);
    for cold_start in [false, true] {
        let mut stateless = request(1);
        stateless.options.cold_start = cold_start;
        let error = engine.generate(stateless).unwrap_err();
        assert!(format!("{error:#}").contains("does not support stateless generation"));
        let error = engine
            .prefill(PrefillRequest {
                prompt: vec![1].into(),
                max_context: None,
                cold_start,
            })
            .unwrap_err();
        assert!(format!("{error:#}").contains("does not support standalone prefill"));
    }
    finish_resident_named_turn(engine, growing, owner, other, request)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn disposable_request(tokens: Vec<u32>, cold_start: bool) -> GenerateRequest {
    let mut request = GenerateRequest::new(tokens);
    request.options.max_new_tokens = 2;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    request.options.cold_start = cold_start;
    request
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
pub(super) fn authored_fixed_resident_engines()
-> anyhow::Result<(tempfile::TempDir, Engine, Engine)> {
    use nxrt_metadata::decoder_workflow::{DecoderFacts, decoder_workflow};
    use nxrt_metadata::{
        BatchLayout, ComponentImplementation, InferenceMetadata, PipelineSpec, TensorContract,
        TensorDimension,
    };
    let directory = tempfile::tempdir()?;
    let path = directory.path();
    let (model, io) = crate::native_decode::resident::write_resident_fixture(path, false, true)?;
    let artifact = "model.onnx.textproto";
    std::fs::rename(model, path.join(artifact))?;
    let stock =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    std::fs::copy(stock.join("tokenizer.json"), path.join("tokenizer.json"))?;
    let mut metadata: InferenceMetadata =
        serde_yaml::from_reader(std::fs::File::open(stock.join("inference_metadata.yaml"))?)?;
    let workflow = decoder_workflow(
        &io,
        ComponentImplementation::Onnx {
            artifact: artifact.into(),
        },
        &DecoderFacts {
            max_sequence_length: Some(16),
            port_contracts: [(
                "logits".into(),
                TensorContract {
                    dtype: "float32".into(),
                    shape: vec![TensorDimension::Fixed(1), TensorDimension::Fixed(2)],
                    optional: false,
                    batch_layout: BatchLayout::RequestAligned { axis: 0 },
                    padding: vec![],
                },
            )]
            .into(),
        },
    )?;
    metadata.pipeline = Some(PipelineSpec {
        workflow,
        additional_workflows: Default::default(),
    });
    std::fs::write(
        path.join("inference_metadata.yaml"),
        serde_yaml::to_string(&metadata)?,
    )?;
    let config = |device| {
        let mut config = EngineConfig {
            native_device: Some(device),
            ..Default::default()
        };
        config.limits.vram_limit = nxrt_scheduler::ResourceLimit::Bytes(64 << 20);
        config
    };
    let engine = Engine::from_dir(
        path,
        config(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
    )?;
    let host = Engine::from_dir(path, config(crate::NativeDecodeDevice::Cpu))?;
    let session = engine.native_session.as_ref().unwrap().inference_session();
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.heterogeneous_plan().unwrap().partitions.len(), 1);
    Ok((directory, engine, host))
}

#[cfg(target_os = "linux")]
fn retained_amd_test_device() -> anyhow::Result<crate::NativeDecodeDevice> {
    use nxrt_ep_api::abi::{
        PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
    };
    // SAFETY: manually enabled test uses a matching, trusted first-party image.
    let plugin = unsafe {
        crate::StrictDevicePluginSpec::new(
            nxrt_session::plugin_interop::amdgpu::discover_amdgpu_plugin_library()?
                .canonicalize()?,
            None,
            "amdgpu_ep",
            nxrt_ir::DeviceType::Rocm,
            PluginSessionOptions::new([(
                "nxrt.pre_factory.amdgpu.masked_flash_graph".into(),
                "aggregate".into(),
            )])?,
            PluginDeviceFactory::Standard(PluginDeviceEnumeration::Plugin),
            PluginDeviceGeometry::Symbolic,
        )?
    };
    Ok(crate::NativeDecodeDevice::TrustedDevicePlugin(plugin))
}

#[cfg(target_os = "linux")]
fn retained_amd_test_config(device: crate::NativeDecodeDevice) -> EngineConfig {
    let mut config = EngineConfig {
        native_device: Some(device),
        context_limit: std::num::NonZeroUsize::new(128),
        auto_enable_mtp: false,
        ..Default::default()
    };
    config.limits.vram_limit = nxrt_scheduler::ResourceLimit::Bytes(1024 << 20);
    config
}

#[cfg(target_os = "linux")]
fn assert_retained_amd_named_turns(mut amd: Engine, mut cpu: Engine) -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    let native = amd.native_session.as_ref().unwrap();
    assert!(native.has_retained_amd_plan());
    assert!(
        native
            .inference_session()
            .execution_provider_fallback_report()
            .is_none()
    );
    assert_eq!(native.inference_session().graph().num_nodes(), 1);
    let retained_limit = native.retained_amd_context_limit().unwrap();
    assert_eq!(retained_limit, 128);
    let configured_limit = amd.context_limit;
    for engine_limit in [None, std::num::NonZeroUsize::new(retained_limit * 2)] {
        amd.context_limit = engine_limit;
        let mut options = GenerateOptions {
            max_new_tokens: 8,
            ..Default::default()
        };
        assert_eq!(amd.effective_max_context(&options), Some(retained_limit));
        amd.apply_generation_context_limit(retained_limit - 1, &mut options)?;
        assert_eq!(options.max_new_tokens, 1);
        assert_eq!(options.max_context, Some(retained_limit));
        assert!(
            amd.apply_generation_context_limit(retained_limit, &mut options)
                .unwrap_err()
                .is::<crate::ContextLimitError>()
        );
    }
    amd.context_limit = configured_limit;
    let error = amd
        .set_active_speculative_mode(SpeculativeMode::PromptLookup {
            ngram: 4,
            max_tokens: 2,
        })
        .unwrap_err();
    assert!(error.to_string().contains("does not support speculation"));
    assert!(matches!(
        amd.resolved_speculative_mode(),
        SpeculativeMode::None
    ));
    let request = |tokens| {
        let mut request = disposable_request(tokens, false);
        request.options.session_prompt_mode = crate::SessionPromptMode::Append;
        request.options.max_new_tokens = 1;
        request.options.top_logprobs = Some(3);
        request
    };
    let before = amd.native_sessions.len();
    let error = amd
        .generate_with_sampler(request(vec![198]), Box::new(crate::GreedySampler))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("requires a named buffered session"),
        "{error:#}"
    );
    assert_eq!(
        amd.native_sessions.len(),
        before,
        "stateless sampler must not create even a temporary session"
    );
    let native = amd.native_session.as_mut().unwrap();
    let error = native.embedding_hidden_sequence(&[198], None).unwrap_err();
    assert!(
        error.to_string().contains("named buffered text only"),
        "{error:#}"
    );
    assert_eq!(native.current_len(), 0);
    let (session, reference) = (amd.create_session()?, cpu.create_session()?);
    let mut speculative = request(vec![198]);
    speculative.options.num_speculative_tokens = Some(2);
    let error = amd.generate_in_session(session, speculative).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not admit speculative requests"),
        "{error:#}"
    );
    assert_eq!(amd.session_token_count(session)?, 0);
    let compare = |actual: &GenerateResult, expected: &GenerateResult| {
        assert_eq!(actual.token_ids, expected.token_ids);
        let score =
            |result: &GenerateResult| result.logprobs.as_ref().unwrap().get(0).unwrap().logprob();
        let (a, b) = (score(actual), score(expected));
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 0.08,
            "AMD selected logprob {a} differs from Native CPU {b}"
        );
    };
    let prompt = [
        151644, 8948, 198, 9707, 11, 1268, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 77091,
        198,
    ];
    let initial: Vec<_> = prompt.into_iter().cycle().take(40).collect();
    let first = amd.generate_in_session(session, request(initial.clone()))?;
    let expected = cpu.generate_in_session(reference, request(initial.clone()))?;
    compare(&first, &expected);
    assert_eq!(first.retained_cache_tokens, 40);
    assert_eq!(amd.session_token_count(session)?, 41);
    let mut replace_pending = initial;
    replace_pending.push(if first.token_ids[0] == 198 { 13 } else { 198 });
    let mut replacement = request(replace_pending);
    replacement.options.session_prompt_mode = crate::SessionPromptMode::Full;
    let error = amd.generate_in_session(session, replacement).unwrap_err();
    assert!(
        error.to_string().contains("complete named history"),
        "{error:#}"
    );
    println!("AMD named prefill committed P=40");
    let discarded: Vec<_> = prompt.into_iter().cycle().skip(3).take(36).collect();
    let control = GenerationControl::new();
    let cancel = control.clone();
    let cancelled = amd
        .generate_in_session_with_control_callbacks(
            session,
            request(discarded),
            control.with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(cancel.cancel());
                }
                Ok(())
            }),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        cancelled.is::<crate::pipeline::GenerationCancelled>(),
        "{cancelled:#}"
    );
    assert_eq!(amd.native_session.as_ref().unwrap().current_len(), 40);
    assert_eq!(amd.session_token_count(session)?, 41);
    println!("AMD named attempt cancelled after chunked forwards, P=40 remains committed");
    let suffix: Vec<_> = prompt.into_iter().cycle().skip(6).take(36).collect();
    let continued = amd.generate_in_session(session, request(suffix.clone()))?;
    let expected = cpu.generate_in_session(reference, request(suffix))?;
    compare(&continued, &expected);
    assert_eq!(continued.retained_cache_tokens, 77);
    assert_eq!(amd.session_token_count(session)?, 78);
    let next = amd.generate_in_session(session, request(vec![]))?;
    let expected = cpu.generate_in_session(reference, request(vec![]))?;
    compare(&next, &expected);
    assert_eq!(next.retained_cache_tokens, 78);
    println!("AMD named continuation committed P=77 then P=78");

    amd.close_session(session)?;
    cpu.close_session(reference)?;
    let session = amd.create_session()?;
    let reference = cpu.create_session()?;
    let fresh = request(prompt.into_iter().cycle().take(40).collect());
    let actual = amd.generate_in_session(session, fresh.clone())?;
    let expected = cpu.generate_in_session(reference, fresh)?;
    compare(&actual, &expected);
    assert_eq!(actual.prefix_cache_hit_len, 0);
    assert_eq!(actual.retained_cache_tokens, 40);
    amd.close_session(session)?;
    cpu.close_session(reference)?;
    Ok(())
}

#[cfg(any(not(feature = "native-cuda"), target_os = "linux"))]
fn authored_symbolic_resident_package(
    indexed: bool,
    hidden: bool,
    masked: bool,
) -> anyhow::Result<tempfile::TempDir> {
    use nxrt_metadata::decoder_workflow::{DecoderFacts, decoder_workflow};
    use nxrt_metadata::*;
    let directory = tempfile::tempdir()?;
    let path = directory.path();
    let artifact = "model.onnx.textproto";
    let graph = r#"
        ir_version: 10
        opset_import { domain: "" version: 11 }
        graph {
          name: "resident-query-prefill"
          initializer { name: "threshold" data_type: 1 dims: 1 dims: 1 float_data: 10 }
          TOKEN_NODES
          node { input: "q" output: "rows" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 1 ints: 3 } }
          node { input: "past_key" input: "rows" output: "next_key" op_type: "Concat" attribute { name: "axis" type: INT i: 2 } }
          node { input: "past_value" input: "rows" output: "next_value" op_type: "Concat" attribute { name: "axis" type: INT i: 2 } }
          node { input: "next_key" output: "total" op_type: "ReduceSum" attribute { name: "axes" type: INTS ints: 1 ints: 2 ints: 3 } attribute { name: "keepdims" type: INT i: 0 } }
          node { input: "total" output: "total_column" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 1 } }
          HIDDEN_NODES
          MASK_NODES
          LOGITS_NODES
          input { name: "ids" type { tensor_type { elem_type: 7 shape { dim { dim_param: "batch" } dim { dim_param: "query" } } } } }
          INDEXED_INPUTS
          MASK_INPUT
          input { name: "past_key" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_param: "past" } dim { dim_value: 1 } } } } }
          input { name: "past_value" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_param: "past" } dim { dim_value: 1 } } } } }
          output { name: "logits" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } LOGIT_ROWS dim { dim_value: 2 } } } } }
          output { name: "next_key" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_param: "present" } dim { dim_value: 1 } } } } }
          HIDDEN_OUTPUT
          output { name: "next_value" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_value: 1 } dim { dim_param: "present" } dim { dim_value: 1 } } } } }
        }
    "#;
    let graph = if hidden {
        graph.replace("HIDDEN_NODES", r#"
          node { input: "q" output: "q_sum" op_type: "ReduceSum" attribute { name: "axes" type: INTS ints: 1 } attribute { name: "keepdims" type: INT i: 1 } }
          node { input: "total_column" input: "q_sum" output: "prior_sum" op_type: "Sub" }
          node { input: "q" input: "prior_sum" output: "hidden_rows" op_type: "Add" }
          node { input: "hidden_rows" output: "hidden" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 2 } }
        "#)
            .replace("HIDDEN_OUTPUT", r#"output { name: "hidden" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_param: "query" } dim { dim_value: 1 } } } } }"#)
    } else {
        graph
            .replace("HIDDEN_NODES", "")
            .replace("HIDDEN_OUTPUT", "")
    };
    let graph = if masked {
        graph
            .replace("MASK_INPUT", r#"input { name: "visible" type { tensor_type { elem_type: 7 shape { dim { dim_param: "batch" } dim { dim_param: "total" } } } } }"#)
            .replace("MASK_NODES", r#"
          node { input: "visible" output: "visible_f32" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
          node { input: "visible_f32" output: "visible_count" op_type: "ReduceSum" attribute { name: "axes" type: INTS ints: 1 } attribute { name: "keepdims" type: INT i: 1 } }
          node { input: "hidden_rows" input: "visible_count" output: "visible_hidden" op_type: "Add" }
          node { input: "q" input: "visible_count" output: "visible_scores" op_type: "Add" }
        "#)
            .replace(r#"input: "hidden_rows" output: "hidden""#, r#"input: "visible_hidden" output: "hidden""#)
    } else {
        graph.replace("MASK_INPUT", "").replace("MASK_NODES", "")
    };
    let graph = if indexed {
        graph
            .replace("TOKEN_NODES", r#"
          node { input: "ids" output: "token_float" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
          node { input: "position_ids" output: "position_float" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }
          node { input: "token_float" input: "position_float" output: "q" op_type: "Add" }
        "#)
            .replace("INDEXED_INPUTS", r#"
          input { name: "position_ids" type { tensor_type { elem_type: 7 shape { dim { dim_param: "batch" } dim { dim_param: "query" } } } } }
          input { name: "logits_indices" type { tensor_type { elem_type: 7 shape { dim { dim_param: "logit_rows" } } } } }
        "#)
            .replace("LOGITS_NODES", r#"
          node { input: "total_column" input: "q" output: "per_query" op_type: "Add" }
          node { input: "per_query" input: "threshold" output: "yes" op_type: "Sub" }
          node { input: "yes" output: "no" op_type: "Neg" }
          node { input: "yes" output: "yes_rows" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 2 } }
          node { input: "no" output: "no_rows" op_type: "Unsqueeze" attribute { name: "axes" type: INTS ints: 2 } }
          node { input: "yes_rows" input: "no_rows" output: "all_scores" op_type: "Concat" attribute { name: "axis" type: INT i: 2 } }
          node { input: "all_scores" input: "logits_indices" output: "logits" op_type: "Gather" attribute { name: "axis" type: INT i: 1 } }
        "#)
            .replace("float_data: 10", "float_data: 23")
            .replace("LOGIT_ROWS", r#"dim { dim_param: "logit_rows" }"#)
    } else {
        graph
            .replace("TOKEN_NODES", r#"node { input: "ids" output: "q" op_type: "Cast" attribute { name: "to" type: INT i: 1 } }"#)
            .replace("LOGITS_NODES", r#"
          node { input: "total_column" input: "threshold" output: "yes" op_type: "Sub" }
          node { input: "yes" output: "no" op_type: "Neg" }
          node { input: "yes" input: "no" output: "logits" op_type: "Concat" attribute { name: "axis" type: INT i: 1 } }
        "#)
            .replace("INDEXED_INPUTS", "")
            .replace("LOGIT_ROWS", "")
            .replace(r#"dim_param: "batch""#, "dim_value: 1")
    };
    let graph = if masked {
        graph.replace(
            r#"input: "total_column" input: "q" output: "per_query""#,
            r#"input: "total_column" input: "visible_scores" output: "per_query""#,
        )
    } else {
        graph
    };
    std::fs::write(path.join(artifact), graph)?;
    let contract = |shape| TensorContract {
        dtype: "float32".into(),
        shape,
        optional: false,
        batch_layout: BatchLayout::RequestAligned { axis: 0 },
        padding: vec![],
    };
    let fixed = TensorDimension::Fixed;
    let state_contract = contract(vec![fixed(1), fixed(1), TensorDimension::Any, fixed(1)]);
    let seed = contract(vec![fixed(1), fixed(1), fixed(0), fixed(1)]);
    let io = DecoderAbi {
        token_input: Some("ids".into()),
        position_ids_input: indexed.then(|| "position_ids".into()),
        logits_indices_input: indexed.then(|| "logits_indices".into()),
        attention_mask_input: masked.then(|| "visible".into()),
        logits_output: Some("logits".into()),
        hidden_output: hidden.then(|| "hidden".into()),
        state_groups: vec![DecoderStateGroup {
            name: "kv".into(),
            kind: StateKind::FullAttention,
            retention: None,
            compression: None,
            extension: None,
            sequence_axis: Some(2),
            layout: "head_major_bnsh".into(),
            aliasing: StateAliasing::Forbidden,
            update: Some(StateUpdate::Append),
            reuse: Default::default(),
            recovery: Default::default(),
            quantization: None,
            ports: [
                (StatePortRole::Key, "past_key", "next_key"),
                (StatePortRole::Value, "past_value", "next_value"),
            ]
            .into_iter()
            .map(|(role, input, output)| DecoderStatePort {
                input: input.into(),
                output: output.into(),
                contract: state_contract.clone(),
                recurrence: ShapeRecurrence::Bounded {
                    axis: 2,
                    max: "package.sequence_capacity".into(),
                },
                maximum_extent: Some(16),
                role: Some(role),
                layer: Some(0),
                batch_axis: Some(0),
                initializer: Some(DecoderStateInitializer {
                    origin: DecoderStateInitializerOrigin::Literal,
                    contract: seed.clone(),
                    value: LiteralValue::Scalar(ScalarValue::Float(0.)),
                }),
            })
            .collect(),
        }],
        ..Default::default()
    };
    let template =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    std::fs::copy(template.join("tokenizer.json"), path.join("tokenizer.json"))?;
    let mut metadata: InferenceMetadata = serde_yaml::from_reader(std::fs::File::open(
        template.join("inference_metadata.yaml"),
    )?)?;
    let mut port_contracts = [(
        "logits".into(),
        contract(if indexed {
            vec![fixed(1), TensorDimension::Any, fixed(2)]
        } else {
            vec![fixed(1), fixed(2)]
        }),
    )]
    .into_iter()
    .collect::<std::collections::BTreeMap<_, _>>();
    if hidden {
        port_contracts.insert(
            "hidden".into(),
            contract(vec![fixed(1), TensorDimension::Any, fixed(1)]),
        );
    }
    metadata.pipeline = Some(PipelineSpec {
        workflow: decoder_workflow(
            &io,
            ComponentImplementation::Onnx {
                artifact: artifact.into(),
            },
            &DecoderFacts {
                max_sequence_length: Some(16),
                port_contracts,
            },
        )?,
        additional_workflows: Default::default(),
    });
    std::fs::write(
        path.join("inference_metadata.yaml"),
        serde_yaml::to_string(&metadata)?,
    )?;
    Ok(directory)
}

#[cfg(all(target_os = "linux", feature = "native-cuda"))]
fn check_cuda_symbolic_prefill(indexed: bool, hidden: bool, masked: bool) -> anyhow::Result<()> {
    use crate::native_decode::resident::take_prefill_rows;
    use crate::pipeline::{GenerationBoundary, GenerationControl};
    let package = authored_symbolic_resident_package(indexed, hidden, masked)?;
    let config = |device| {
        let mut config = EngineConfig {
            native_device: Some(device),
            ..Default::default()
        };
        config.limits.vram_limit = nxrt_scheduler::ResourceLimit::Bytes(64 << 20);
        config
    };
    let mut cuda = Engine::from_dir(
        package.path(),
        config(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
    )?;
    let mut host = Engine::from_dir(package.path(), config(crate::NativeDecodeDevice::Cpu))?;
    let compiled = cuda.native_session.as_ref().unwrap().inference_session();
    assert!(compiled.execution_provider_fallback_report().is_none());
    assert_eq!(compiled.heterogeneous_plan().unwrap().partitions.len(), 1);
    if hidden {
        let expected = host.embed(&[2, 1, 3])?;
        assert_eq!(expected, [if masked { 6. } else { 3. }]);
        assert_eq!(cuda.embed(&[2, 1, 3])?, expected);
    }
    let id = cuda.create_session()?;
    let host_id = host.create_session()?;
    cuda.native_session
        .as_mut()
        .unwrap()
        .set_prefill_chunk_size(Some(5));
    let request = |tokens: Vec<TokenId>| {
        let mut request = disposable_request(tokens, false);
        request.options.session_prompt_mode = crate::SessionPromptMode::Append;
        request.options.max_new_tokens = 1;
        request.options.top_logprobs = Some(2);
        request
    };
    let first = request(vec![2, 1, 3, 1, 2]);
    let expected = host.generate_in_session(host_id, first.clone())?;
    let actual = cuda.generate_in_session(id, first)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    if indexed {
        // Position IDs bring the cache sum to 19. The first row scores
        // 19+2-23<0 and the last scores 19+6-23>0.
        assert_eq!(actual.token_ids, [0]);
    }
    assert_eq!(actual.logprobs, expected.logprobs);
    assert_eq!(actual.retained_cache_tokens, 5);
    assert_eq!(take_prefill_rows(), [5]);
    let prior = cuda
        .resident_decoder_state
        .retirement_probe()
        .context("expected committed append state")?;
    if hidden {
        assert_eq!(cuda.embed(&[2])?, [if masked { 3. } else { 2. }]);
        assert_eq!(cuda.native_session.as_ref().unwrap().current_len(), 5);
        assert_eq!(cuda.session_token_count(id)?, 6);
        assert!(!prior());
        if masked {
            let mask = nxrt_session::Tensor::from_i64(&[1, 5], &[1, 0, 1, 0, 1])?;
            let values =
                crate::native_decode::NativeRequestInputValues::new(vec![("visible".into(), mask)]);
            let control = cuda.with_native_request_inputs(&values, |_| {
                anyhow::bail!("the generated mask was unexpectedly overridden")
            });
            assert!(
                matches!(control, Err::<(), _>(error) if error.to_string().contains("generated token/position/mask"))
            );
        }
        let error = cuda
            .embed_with_options(
                &[2],
                crate::EmbeddingOptions {
                    hidden_state_output: Some("logits".into()),
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("must request the declared hidden output"),
            "{error:#}"
        );
    }
    cuda.native_session
        .as_mut()
        .unwrap()
        .set_prefill_chunk_size(Some(2));
    let append = request(vec![1, 2, 3, 1]);
    let control = GenerationControl::new();
    let cancel = control.clone();
    let error = cuda
        .generate_in_session_with_control_callbacks(
            id,
            append.clone(),
            control.with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(cancel.cancel());
                }
                Ok(())
            }),
            None,
            None,
        )
        .unwrap_err();
    assert!(
        error.is::<crate::pipeline::GenerationCancelled>(),
        "{error:#}"
    );
    assert_eq!(take_prefill_rows(), [2, 2, 1]);
    assert_eq!(cuda.session_token_count(id)?, 6);
    assert_eq!(cuda.native_session.as_ref().unwrap().current_len(), 5);
    assert!(!prior());
    let expected = host.generate_in_session(host_id, append.clone())?;
    let actual = cuda.generate_in_session(id, append)?;
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_eq!(actual.logprobs, expected.logprobs);
    assert_eq!(actual.retained_cache_tokens, 10);
    assert_eq!(take_prefill_rows(), [2, 2, 1]);
    assert!(prior());
    if indexed {
        assert_eq!(actual.token_ids, [0]);
    }
    let continuation = request(vec![]);
    let expected = host.generate_in_session(host_id, continuation.clone())?;
    let actual = cuda.generate_in_session(id, continuation)?;
    assert_eq!(actual.logprobs, expected.logprobs);
    assert_eq!(actual.retained_cache_tokens, 11);
    assert_eq!(take_prefill_rows(), [1]);
    let last = cuda
        .resident_decoder_state
        .retirement_probe()
        .context("expected committed continuation state")?;
    cuda.close_session(id)?;
    assert!(last());
    if hidden && !masked {
        drop(cuda);
        drop(host);
        let path = package.path().join("model.onnx.textproto");
        let source = std::fs::read_to_string(&path)?;
        let declared = r#"output { name: "hidden" type { tensor_type { elem_type: 1 shape { dim { dim_param: "batch" } dim { dim_param: "query" } dim { dim_value: 1 } } } } }"#;
        assert!(source.contains(declared));
        std::fs::write(
            &path,
            source.replace(declared, &declared.replace("dim_value: 1", "dim_value: 2")),
        )?;
        let result = Engine::from_dir(
            package.path(),
            config(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
        );
        let Err(error) = result else {
            anyhow::bail!("symbolic CUDA admitted hidden width 2 for a width-1 computation");
        };
        assert!(
            format!("{error:#}").contains("declared feature width 2"),
            "{error:#}"
        );
    } else if indexed {
        drop(cuda);
        drop(host);
        let model = package.path().join("model.onnx.textproto");
        let graph = std::fs::read_to_string(&model)?;
        std::fs::write(
            &model,
            graph
                .replace(r#"dim_param: "logit_rows" } } }"#, "dim_value: 1 } } }")
                .replace(
                    r#"dim_param: "logit_rows" } dim { dim_value: 2"#,
                    "dim_value: 2 } dim { dim_value: 2",
                ),
        )?;
        let result = Engine::from_dir(
            package.path(),
            config(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
        );
        let Err(error) = result else {
            anyhow::bail!("indexed CUDA prefill admitted a two-row declared logits output");
        };
        assert!(
            format!("{error:#}").contains("logits 'logits' axis 1"),
            "{error:#}"
        );
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn finish_resident_named_turn(
    engine: &mut Engine,
    growing: bool,
    owner: SessionId,
    other: SessionId,
    request: impl Fn(u32) -> GenerateRequest,
) -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl, StreamingGenerationControl};
    let error = engine
        .generate_committed_stream_with_tool_policy_callbacks(
            Some(owner),
            request(1),
            ToolCallPolicy::Disabled,
            StreamingGenerationControl::new(),
            None,
            None,
        )
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support resumable streaming"));
    let tokenizer = engine.tokenizer.as_ref().unwrap().clone();
    let chain = crate::ProcessorChain::new(crate::ProcessorAllocationScope::standalone(64));
    let error = engine
        .generate_native_from_token_ids(&[1], &request(1).options, &chain, &tokenizer)
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support teacher-forced generation"));
    let error = engine.external_kv_model_path().unwrap_err();
    assert!(format!("{error:#}").contains("does not support external KV"));
    let error = engine
        .generate_with_pipeline_request(crate::pipeline::PipelineGenerateRequest::new(request(1)))
        .unwrap_err();
    assert!(format!("{error:#}").contains("does not support pipeline generation"));
    assert!(engine.native_decode_session_mut().is_none());
    assert!(engine.reset_session(owner).is_err());
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    assert_eq!(engine.session_token_count(owner)?, 2);
    let error = engine.generate_in_session(other, request(1)).unwrap_err();
    assert!(format!("{error:#}").contains("one named, append-only conversation"));
    let error = engine
        .rewind_session_to(owner, SessionPosition::new(0))
        .unwrap_err();
    assert!(format!("{error:#}").contains("cannot rewind resident state"));
    let authority = GenerationControl::new();
    let cancellation = authority.clone();
    let control = authority.with_checkpoint(move |boundary| {
        if boundary == GenerationBoundary::BeforeSemanticCommit {
            assert!(cancellation.cancel());
        }
        Ok(())
    });
    let error = engine
        .generate_in_session_with_control_callbacks(owner, request(9), control, None, None)
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<crate::pipeline::GenerationCancelled>()
            .is_some(),
        "{error:#}"
    );
    assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 1);
    assert_eq!(engine.session_token_count(owner)?, 2);
    let retry = engine.generate_in_session(owner, request(9))?;
    assert_eq!(retry.token_ids, [0]);
    assert_eq!(retry.retained_cache_tokens, 3);
    if growing {
        let mut over_limit = request(12);
        over_limit.prompt = vec![12, 13].into();
        let error = engine.generate_in_session(owner, over_limit).unwrap_err();
        assert!(
            format!("{error:#}").contains("above its authored maximum"),
            "{error:#}"
        );
        assert_eq!(engine.native_session.as_ref().unwrap().current_len(), 3);
        assert_eq!(engine.session_token_count(owner)?, 4);
        let continued = engine.generate_in_session(owner, request(12))?;
        assert_eq!(continued.retained_cache_tokens, 5);
    }
    Ok(())
}

fn content_dependent_kv_fixture(source: &str) -> anyhow::Result<String> {
    use nxrt_loader::proto::onnx::{AttributeProto, attribute_proto::AttributeType};
    let mut model = onnx_std::textproto::from_textproto(source)?.to_proto()?;
    let graph = model
        .graph
        .as_mut()
        .context("native cancellation fixture needs a graph")?;
    let cast = graph
        .node
        .iter_mut()
        .find(|node| node.output == ["cast_input_ids"])
        .context("native cancellation fixture needs the input Cast")?;
    anyhow::ensure!(
        cast.op_type == "Cast" && cast.input == ["attention_mask"],
        "native cancellation fixture's Cast no longer consumes attention_mask"
    );
    cast.input = vec!["input_ids".into()];
    for kind in ["key", "value"] {
        let output = format!("present.0.{kind}");
        let node = graph
            .node
            .iter_mut()
            .find(|node| node.output == [output.as_str()])
            .with_context(|| format!("native cancellation fixture needs {output}"))?;
        anyhow::ensure!(
            node.op_type == "Identity" && node.input == ["current_kv"],
            "native cancellation fixture's {output} is no longer the current_kv identity"
        );
        node.op_type = "Concat".into();
        node.input = vec![format!("past_key_values.0.{kind}"), "current_kv".into()];
        node.attribute = vec![AttributeProto {
            name: "axis".into(),
            i: Some(2),
            r#type: AttributeType::Int as i32,
            ..AttributeProto::default()
        }];
    }
    Ok(onnx_std::textproto::to_textproto(
        &onnx_std::Model::from_proto(model)?,
    )?)
}

pub(super) fn compressed_native_engine(
    directory: &Path,
    prefix_reusable: bool,
) -> anyhow::Result<Engine> {
    compressed_native_engine_with_batch(directory, prefix_reusable, None)
}

fn compressed_native_engine_with_batch(
    directory: &Path,
    prefix_reusable: bool,
    batch: Option<usize>,
) -> anyhow::Result<Engine> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-deepseek-v4-csa");
    for name in ["inference_metadata.yaml", "model.onnx.textproto"] {
        std::fs::copy(source.join(name), directory.join(name))?;
    }
    let metadata: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(
        source.join("inference_metadata.yaml"),
    )?)?;
    let vocab_size = metadata["package"]["tokenizer"]["vocab_size"]
        .as_u64()
        .context("fixture vocabulary size")?;
    let vocab: serde_json::Map<String, serde_json::Value> = (0..vocab_size)
        .map(|token| (format!("t{token}"), serde_json::json!(token)))
        .collect();
    std::fs::write(
        directory.join("tokenizer.json"),
        serde_json::to_vec(&serde_json::json!({
            "version":"1.0", "truncation":null, "padding":null, "added_tokens":[], "normalizer":null,
            "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
            "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"t0"}
        }))?,
    )?;
    if prefix_reusable {
        let path = directory.join("inference_metadata.yaml");
        let metadata = std::fs::read_to_string(&path)?;
        anyhow::ensure!(
            metadata.contains("prefix_reusable: false"),
            "compressed fixture must declare prefix-reuse authority"
        );
        std::fs::write(
            path,
            metadata.replace("prefix_reusable: false", "prefix_reusable: true"),
        )?;
    }
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: batch,
            ..EngineConfig::default()
        },
    )
}

fn tiny_native_cold_request(speculative: bool) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(vec![0]));
    request.options.max_new_tokens = 3;
    request.options.temperature = 0.0;
    request.options.greedy = true;
    request.options.stop_on_eos = false;
    if speculative {
        request.options.speculative_mode = Some(crate::SpeculativeMode::PromptLookup {
            ngram: 1,
            max_tokens: 2,
        });
    }
    request
}

fn native_speculative_per_position_fixture(directory: &Path) -> anyhow::Result<Engine> {
    use nxrt_loader::proto::onnx::{self, AttributeProto, NodeProto, TensorProto};
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    for file in ["inference_metadata.yaml", "tokenizer.json"] {
        std::fs::copy(source.join(file), directory.join(file))?;
    }
    let mut model = onnx_std::textproto::from_textproto(&std::fs::read_to_string(
        source.join("model.onnx.textproto"),
    )?)?
    .to_proto()?;
    let graph = model.graph.as_mut().context("speculative fixture graph")?;
    let constant = graph
        .node
        .iter_mut()
        .find(|node| node.output == ["logits"])
        .context("fixture logits constant")?;
    constant.output = vec!["base_logits".into()];
    graph.initializer.push(TensorProto {
        name: "vocab_width".into(),
        dims: vec![1],
        data_type: onnx::tensor_proto::DataType::Int64 as i32,
        int64_data: vec![2],
        ..Default::default()
    });
    graph.node.extend([
        NodeProto {
            op_type: "Shape".into(),
            input: vec!["input_ids".into()],
            output: vec!["token_shape".into()],
            ..Default::default()
        },
        NodeProto {
            op_type: "Concat".into(),
            input: vec!["token_shape".into(), "vocab_width".into()],
            output: vec!["logits_shape".into()],
            attribute: vec![AttributeProto {
                name: "axis".into(),
                i: Some(0),
                r#type: onnx::attribute_proto::AttributeType::Int as i32,
                ..Default::default()
            }],
            ..Default::default()
        },
        NodeProto {
            op_type: "Expand".into(),
            input: vec!["base_logits".into(), "logits_shape".into()],
            output: vec!["logits".into()],
            ..Default::default()
        },
    ]);
    let output = graph
        .output
        .iter_mut()
        .find(|port| port.name == "logits")
        .context("fixture logits output")?;
    let Some(onnx::type_proto::Value::TensorType(tensor)) =
        output.r#type.as_mut().and_then(|kind| kind.value.as_mut())
    else {
        anyhow::bail!("fixture logits tensor type");
    };
    tensor.shape.as_mut().context("fixture logits shape")?.dim[1].value = Some(
        onnx::tensor_shape_proto::dimension::Value::DimParam("sequence".into()),
    );
    std::fs::write(
        directory.join("model.onnx.textproto"),
        onnx_std::textproto::to_textproto(&onnx_std::Model::from_proto(model)?)?,
    )?;
    // This authored graph emits per-row constants and appends exact cast
    // mask values to KV. It has no sequence reduction or mutable kernel;
    // every retained row is exactly the same under successive one-row calls.
    let metadata_path = directory.join("inference_metadata.yaml");
    let mut metadata: serde_yaml::Value = serde_yaml::from_slice(&std::fs::read(&metadata_path)?)?;
    metadata["model"]["target_verification"] =
        serde_yaml::Value::String("prefix_equivalent".into());
    std::fs::write(metadata_path, serde_yaml::to_string(&metadata)?)?;
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}

fn prefill_request(tokens: &[TokenId]) -> PrefillRequest {
    PrefillRequest {
        prompt: GeneratePrompt::TokenIds(tokens.to_vec()),
        max_context: None,
        cold_start: false,
    }
}

fn native_prefill_content_engine(directory: &Path, reusable: bool) -> anyhow::Result<Engine> {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-native-engine");
    let metadata = std::fs::read_to_string(source.join("inference_metadata.yaml"))?;
    let metadata = if reusable {
        metadata
    } else {
        anyhow::ensure!(
            metadata.contains("prefix_reusable: true"),
            "fixture must declare its reuse policy"
        );
        metadata.replace("prefix_reusable: true", "prefix_reusable: false")
    };
    std::fs::write(directory.join("inference_metadata.yaml"), metadata)?;
    std::fs::copy(
        source.join("tokenizer.json"),
        directory.join("tokenizer.json"),
    )?;
    std::fs::write(
        directory.join("model.onnx.textproto"),
        content_dependent_kv_fixture(&std::fs::read_to_string(
            source.join("model.onnx.textproto"),
        )?)?,
    )?;
    Engine::from_dir(
        directory,
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            ..Default::default()
        },
    )
}

/// An engine whose package the interpreter drives, sharing one scheduler.
///
/// `holds_decode_core()` is false here (no `session`, no `native_session`),
/// so generation takes the no-decode-core branch #1723 introduced and #1900
/// wired admission into. `budget_bytes` is the whole KV byte budget, which
/// is what decides whether a request is admitted at all.
///
/// This literal was written out three times across these tests before it
/// was a helper; every field but the budget was identical in all three, and
/// a fixture that is copied is a fixture that drifts.
fn interpreted_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::Stateless,
    )
}

/// The same fixture over a package that declares session-scoped state.
///
/// `create_session` refuses a package that publishes tokens and declares no
/// conversation, so a test that opens a session needs one that does. Kept
/// as a separate constructor rather than a flag on every call site: the
/// stateless fixture is the right one everywhere a session is not opened,
/// and the two differ in exactly one declared property.
fn interpreted_session_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::LoopCarriedSession,
    )
}

/// An engine whose package carries its conversation as a prompt prefix,
/// which is the only shape whose turns cost more than the request states.
fn interpreted_conversation_engine_with_byte_budget(budget_bytes: u64) -> anyhow::Result<Engine> {
    interpreted_engine_inner(
        budget_bytes,
        crate::pipeline::generation::TestSessionShape::PromptPrefixConversation,
    )
}

fn interpreted_engine_inner(
    budget_bytes: u64,
    shape: crate::pipeline::generation::TestSessionShape,
) -> anyhow::Result<Engine> {
    let tokenizer_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-llm/tokenizer.json")
        .canonicalize()?;
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;
    let scheduler_config = nxrt_scheduler::SchedulerConfig {
        bytes_per_token: Some(10),
        ..nxrt_scheduler::SchedulerConfig::default()
    };
    let governor = EngineResources::new(
        ResourceLimits::default(),
        false,
        ModelKvConfig::known(10, 1),
        0,
    )?;
    let mut engine = Engine {
        context_limit: None,
        #[cfg(any(test, feature = "test-output-staging"))]
        native_stream_test_gate: None,
        #[cfg(feature = "workflow-test-support")]
        workflow_selection_test_gate: None,
        session_fork_origin: SessionForkOrigin::new(),
        workflow: Box::new(match shape {
            crate::pipeline::generation::TestSessionShape::Stateless => {
                crate::pipeline::generation::test_decoder_runtime()?
            }
            crate::pipeline::generation::TestSessionShape::LoopCarriedSession => {
                crate::pipeline::generation::test_session_decoder_runtime()?
            }
            crate::pipeline::generation::TestSessionShape::PromptPrefixConversation => {
                crate::pipeline::generation::test_conversation_decoder_runtime()?
            }
        }),
        workflow_sessions: HashMap::new(),
        workflow_session_ids: SharedSessionIds::new(),
        decode_backend: EngineDecodeBackend::Native,
        metadata: InferenceMetadata::default(),
        metadata_hints: MetadataHints::default(),
        kv_cache: PagedKvCache::new(1, 1),
        prefix_cache: RecurrentPrefixes::default(),
        kv_model: None,
        scheduler: Scheduler::with_byte_budget(
            scheduler_config,
            nxrt_scheduler::ByteBudget::new(budget_bytes),
        ),
        governor: Arc::new(governor),
        native_session: None,
        resident_decoder_state: Default::default(),
        native_adapters: None,
        weight_placement: None,
        memory_strategy_plan: MemoryStrategyPlan::unknown(0, None, "test engine fixture"),
        native_sessions: HashMap::new(),
        native_active_session: None,
        native_active_cut: Default::default(),
        native_session_ids: SharedSessionIds::new(),
        native_access_counter: 0,
        native_default_session: None,
        native_retention: crate::engine::NativeSessionRetention::Lru(8),
        native_recurrent_prefix_stats: RecurrentPrefixCacheStats::default(),
        tiered_prefix_store: None,
        tiered_prefix_identity: Default::default(),
        native_proposer: None,
        proposer_pool: Arc::new(std::sync::Mutex::new(
            crate::speculative::pool::ProposerPool::new(),
        )),
        sidecar_load_context: None,
        tokenizer: Some(Arc::new(tokenizer)),
        fim_config: None,
        num_speculative_tokens: 1,
        speculative_mode: SpeculativeMode::None,
        last_speculative_stats: SpeculativeStats::default(),
        connector: ConnectorBridge::null(),
        external_kv_request: None,
        _prepared_model: None,
    };
    // This fixture's actual hosted workflow is ORT reference and owns no
    // Native components. Prove the mismatched Native claim is rejected,
    // then use its declared backend for scheduler acceptance/error tests.
    let error = engine.processor_allocation_scope().err().context(
        "a Native claim without loaded Native components must refuse processor allocation",
    )?;
    anyhow::ensure!(
        format!("{error:#}").contains("require loaded Native components"),
        "{error:#}"
    );
    engine.decode_backend = EngineDecodeBackend::Ort;
    Ok(engine)
}

mod admission;
mod buffered;
mod channels;
mod deadlines;
mod embeddings;
mod lookup;
mod prefix;
mod progress;
