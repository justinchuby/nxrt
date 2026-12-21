use super::*;
use nxrt_ep_api::abi::{
    PluginDeviceEnumeration, PluginDeviceFactory, PluginDeviceGeometry, PluginSessionOptions,
};
use nxrt_model_io::gguf_source::GgufSourceSelection;

const DIGEST: &str = "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83";

fn source() -> anyhow::Result<GgufSourceSelection> {
    let path = std::path::PathBuf::from(
        std::env::var_os("SMOLLM2_AMD_GGUF")
            .context("set SMOLLM2_AMD_GGUF to the pinned SmolLM2-135M-Instruct Q8_0 checkpoint")?,
    );
    GgufSourceSelection::exact(vec![path])
}

fn config(device: crate::NativeDecodeDevice) -> EngineConfig {
    let mut config = EngineConfig {
        native_device: Some(device),
        context_limit: std::num::NonZeroUsize::new(128),
        native_decode_batch: Some(1),
        auto_enable_mtp: false,
        ..Default::default()
    };
    config.limits.vram_limit = nxrt_scheduler::ResourceLimit::Bytes(1024 << 20);
    config
}

fn amd_device(path: &std::path::Path) -> anyhow::Result<crate::NativeDecodeDevice> {
    // SAFETY: the hardware test uses the stage-matched first-party library;
    // the preparation test uses an inert file and never opens it as code.
    let spec = unsafe {
        crate::StrictDevicePluginSpec::new(
            path.canonicalize()?,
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
    Ok(crate::NativeDecodeDevice::TrustedDevicePlugin(spec))
}

fn prepare(
    source: &GgufSourceSelection,
    config: &EngineConfig,
) -> anyhow::Result<std::sync::Arc<crate::PreparedModel>> {
    let prepared =
        Engine::prepare_gguf_source(source, config, None, crate::ModelLoadControl::uncancelled())?;
    let imported = prepared.import().context("missing original GGUF mapping")?;
    let [mapped] = imported.sources.as_slice() else {
        anyhow::bail!("the pinned original SmolLM2 checkpoint must use one admitted mapping")
    };
    let expected: [u8; 32] =
        std::array::from_fn(|i| u8::from_str_radix(&DIGEST[2 * i..2 * i + 2], 16).unwrap());
    assert_eq!(mapped.digest(), expected);
    Ok(prepared)
}

#[test]
#[ignore = "requires pinned SMOLLM2_AMD_GGUF; does not load a plugin or GPU"]
fn smollm2_q8_bare_retained_amd_preparation() -> anyhow::Result<()> {
    let source = source()?;
    let cpu = prepare(&source, &config(crate::NativeDecodeDevice::Cpu))
        .context("SmolLM2 Q8_0 CPU GGUF import")?;
    let input = cpu.import().unwrap();
    println!(
        "CPU import: {} logical nodes, {} inputs, {} outputs",
        input.graph.num_nodes(),
        input.graph.inputs().len(),
        input.graph.outputs().len(),
    );
    let root = tempfile::tempdir()?;
    let inert = root.path().join("not-a-library.txt");
    std::fs::write(&inert, "driverless preparation only")?;
    let amd = prepare(&source, &config(amd_device(&inert)?))
        .context("SmolLM2 Q8_0 strict AMD FP16 preparation")?;
    let imported = amd.import().unwrap();
    let graph = amd.execution_graph(imported);
    let abi = amd
        .inference_metadata()
        .and_then(nxrt_metadata::InferenceMetadata::decoder_io)
        .context("missing specialized decoder roles")?;
    let carry = abi.state_groups.iter().flat_map(|group| &group.ports);
    assert_eq!(
        (
            graph.num_nodes(),
            graph.inputs().len(),
            graph.outputs().len()
        ),
        (701, 64, 62)
    );
    assert_eq!(carry.clone().count(), 60);
    assert!(carry.clone().all(|port| {
        port.contract.dtype == "float16"
            && port
                .initializer
                .as_ref()
                .is_some_and(|seed| seed.contract.dtype == "float16")
    }));
    assert_eq!(amd.retained_amd_gguf_budget(), Some(1024 << 20));
    let mut counts = std::collections::BTreeMap::new();
    for node in graph.nodes().values() {
        *counts
            .entry((node.domain(), node.op_type.as_str()))
            .or_insert(0) += 1;
    }
    println!(
        "AMD preparation: {} nodes, {} inputs, {} outputs, {} FP16 carry pairs; operator inventory {counts:?}",
        graph.num_nodes(),
        graph.inputs().len(),
        graph.outputs().len(),
        carry.count(),
    );
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires pinned SMOLLM2_AMD_GGUF and the matching strict AMD plugin on gfx942"]
fn smollm2_q8_bare_retained_amd_named_turns() -> anyhow::Result<()> {
    use crate::pipeline::{GenerationBoundary, GenerationControl};

    let source = source()?;
    let cpu_config = config(crate::NativeDecodeDevice::Cpu);
    let mut cpu = Engine::from_prepared(prepare(&source, &cpu_config)?, cpu_config)
        .context("SmolLM2 Q8_0 Native CPU load")?;
    let mut amd_config = config(amd_device(
        &nxrt_session::plugin_interop::amdgpu::discover_amdgpu_plugin_library()?,
    )?);
    let prepared = prepare(&source, &amd_config).context("SmolLM2 Q8_0 AMD preparation")?;
    amd_config.native_device = None;
    let mut amd = Engine::from_prepared(prepared, amd_config)
        .context("SmolLM2 Q8_0 strict AMD claim, compile and retained invocation")?;
    let native = amd
        .native_session
        .as_ref()
        .context("missing Native decoder")?;
    assert!(native.has_retained_amd_plan());
    assert_eq!(native.retained_amd_context_limit(), Some(128));
    let session = native.inference_session();
    assert!(session.execution_provider_fallback_report().is_none());
    assert_eq!(session.graph().num_nodes(), 1);
    assert_eq!((session.inputs().len(), session.outputs().len()), (64, 62));
    assert_eq!(
        session
            .outputs()
            .iter()
            .filter(|port| port.dtype == nxrt_ir::DataType::Float16)
            .count(),
        60
    );
    println!("SmolLM2 Q8_0 strict compile and retained invocation accepted");
    let (active, reference) = (amd.create_session()?, cpu.create_session()?);
    let request = |tokens: Vec<u32>| {
        let mut request = disposable_request(tokens, false);
        request.options.session_prompt_mode = crate::SessionPromptMode::Append;
        request.options.max_new_tokens = 1;
        request.options.top_logprobs = Some(3);
        request
    };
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
    let prompt = cpu.tokenize("A small town has three bridges. The first bridge crosses the river near the market. The second bridge connects two parks. The third bridge is used by trains.")?;
    assert!(prompt.len() >= 20);
    let sequence = |skip, take| {
        prompt
            .iter()
            .copied()
            .cycle()
            .skip(skip)
            .take(take)
            .collect()
    };
    let first = amd
        .generate_in_session(active, request(sequence(0, 40)))
        .context("SmolLM2 Q8_0 retained plan allocation and first chunked turn")?;
    let expected = cpu.generate_in_session(reference, request(sequence(0, 40)))?;
    compare(&first, &expected);
    assert_eq!(first.retained_cache_tokens, 40);
    assert_eq!(amd.session_token_count(active)?, 41);
    println!("AMD named prefill committed P=40");

    let cancel = GenerationControl::new();
    let signaller = cancel.clone();
    let error = amd
        .generate_in_session_with_control_callbacks(
            active,
            request(sequence(3, 36)),
            cancel.with_checkpoint(move |boundary| {
                if boundary == GenerationBoundary::BeforeSemanticCommit {
                    assert!(signaller.cancel());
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
    assert_eq!(amd.native_session.as_ref().unwrap().current_len(), 40);
    assert_eq!(amd.session_token_count(active)?, 41);
    println!("AMD named attempt cancelled after chunked forwards, P=40 remains committed");

    let continued = amd.generate_in_session(active, request(sequence(6, 36)))?;
    let expected = cpu.generate_in_session(reference, request(sequence(6, 36)))?;
    compare(&continued, &expected);
    assert_eq!(continued.retained_cache_tokens, 77);
    assert_eq!(amd.session_token_count(active)?, 78);
    let next = amd.generate_in_session(active, request(vec![]))?;
    let expected = cpu.generate_in_session(reference, request(vec![]))?;
    compare(&next, &expected);
    assert_eq!(next.retained_cache_tokens, 78);
    println!("AMD named continuation committed P=77 then P=78");
    Ok(())
}
