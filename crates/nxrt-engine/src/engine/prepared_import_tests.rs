use super::*;
use crate::ImportedKvStorage;
use nxrt_ir::DataType;
use nxrt_model_io::gguf_source::GgufSourceSelection;
use nxrt_scheduler::{ResourceLimit, ResourceLimits};
use serde_json::Value;
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/gemma2_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_edge_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/gguf_decoder_q4_source.rs"
    ));
    #[allow(dead_code)]
    mod encoding_wire {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../nxrt-loader/tests/support/gguf_split_encoding.rs"
        ));
    }
    impl Fixture {
        pub fn bare_gemma2(&self, include_scale: bool) -> Vec<u8> {
            let mut facts = self.gemma2_facts(false);
            if !include_scale {
                facts.retain(|fact| {
                    !matches!(
                        fact.0.as_str(),
                        "gemma2.attention.scale" | "gemma2.attention.query_pre_attn_scalar"
                    )
                });
            }
            facts.extend(
                self.bare_facts(64)
                    .into_iter()
                    .filter(|fact| fact.0.starts_with("tokenizer.")),
            );
            wire::container(&facts, &self.wire)
        }
    }
    impl Fixture {
        pub fn bare_quantized_split_with_alignment(&self, alignment: u32) -> [Vec<u8>; 3] {
            let split = |no| encoding_wire::split(no, 3, self.wire.len() as i32);
            let mut facts = self.bare_facts(128);
            facts.push((
                "general.alignment".into(),
                4,
                alignment.to_le_bytes().to_vec(),
            ));
            facts.extend(split(0));
            let middle = self.wire.len() / 2;
            [
                encoding_wire::container(&facts, &[], alignment as usize),
                encoding_wire::container(&split(1), &self.wire[..middle], alignment as usize),
                encoding_wire::container(&split(2), &self.wire[middle..], alignment as usize),
            ]
        }
        pub fn bare_split_containers(&self) -> [Vec<u8>; 3] {
            let split = |number: u16| {
                vec![
                    ("split.no".into(), 2, number.to_le_bytes().to_vec()),
                    ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
                    (
                        "split.tensors.count".into(),
                        5,
                        (self.wire.len() as i32).to_le_bytes().to_vec(),
                    ),
                ]
            };
            let mut facts = self.bare_facts(128);
            facts.extend(split(0));
            let middle = self.wire.len() / 2;
            [
                wire::container(&facts, &[]),
                wire::container(&split(1), &self.wire[..middle]),
                wire::container(&split(2), &self.wire[middle..]),
            ]
        }
    }
}

fn config() -> EngineConfig {
    // The legacy independent fixture oracles compute unrounded F32 history
    // and F32 projection activations.
    EngineConfig {
        gguf_import: crate::GgufImportPolicy {
            kv_storage: ImportedKvStorage::Float32,
            packed_activation_arithmetic: crate::ArithmeticPreference::FLOAT32,
            ..Default::default()
        },
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(crate::NativeDecodeDevice::Cpu),
        limits: ResourceLimits {
            vram_limit: ResourceLimit::Bytes(128 * 1024 * 1024),
            host_ram_limit: ResourceLimit::Bytes(256 * 1024 * 1024),
            disk_spill_limit: None,
            os_memory_reserve: None,
        },
        ..Default::default()
    }
}
#[path = "../../tests/support/gguf_cache_oracle.rs"]
mod gguf_cache_oracle;
use gguf_cache_oracle::near;

fn cache_oracle(engine: &mut Engine, expected: &std::collections::BTreeMap<String, Vec<f32>>) {
    let memory = engine.governor.memory().clone();
    let session = engine.native_decode_session_mut().unwrap();
    let snapshot = session.snapshot_past().unwrap();
    let layout = snapshot
        .portable_layout(crate::NativeStateFileLimits::default(), &memory)
        .unwrap();
    let description = serde_json::to_value(&layout).unwrap();
    let mut payload = Vec::new();
    snapshot
        .write_portable_payload(&layout, &mut payload)
        .unwrap();
    let mut cursor = 0usize;
    let mut actual = std::collections::BTreeMap::new();
    let mut tensor = |name: &str, dtype: u64, shape: &Value| {
        let count: usize = shape
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as usize)
            .product();
        let width = match dtype {
            1 => 4,
            10 | 16 => 2,
            _ => panic!("unexpected oracle dtype {dtype}"),
        };
        let raw = &payload[cursor..cursor + count * width];
        cursor += raw.len();
        let values = raw
            .chunks_exact(width)
            .map(|b| match dtype {
                1 => f32::from_le_bytes(b.try_into().unwrap()),
                10 => half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32(),
                16 => half::bf16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32(),
                _ => unreachable!(),
            })
            .collect::<Vec<_>>();
        actual.insert(name.to_owned(), (dtype, values));
    };
    for spec in description["past"].as_array().unwrap() {
        tensor(
            &spec["name"]
                .as_str()
                .unwrap()
                .replacen("past_key_values.", "present.", 1),
            spec["dtype"].as_u64().unwrap(),
            &spec["shape"],
        );
    }
    if let Some(cpu) = description["cpu"].as_array() {
        for spec in cpu {
            tensor(
                spec["pair"][0].as_str().unwrap(),
                spec["dtype"].as_u64().unwrap(),
                &spec["shape"],
            );
        }
    }
    let expected_count = expected
        .keys()
        .filter(|name| name.starts_with("present."))
        .count();
    assert_eq!(
        actual.len(),
        expected_count,
        "every actual cache must participate in the independent byte-value oracle"
    );
    for (name, (dtype, values)) in actual {
        let storage = DataType::from_onnx(dtype as i32).unwrap();
        gguf_cache_oracle::compare(&values, expected.get(&name).unwrap(), &name, storage);
    }
}

fn assert_prepared_tokenizer_is_owned_not_a_fake_artifact(
    engine: &Engine,
    path: &std::path::Path,
    format: nxrt_metadata::TokenizerArtifactFormat,
) {
    let prepared = engine._prepared_model.as_ref().unwrap();
    let facts = prepared
        .inference_metadata()
        .unwrap()
        .package
        .as_ref()
        .unwrap()
        .tokenizer
        .as_ref()
        .unwrap();
    assert!(
        facts.artifacts.is_empty(),
        "sealed tokenizer has no external package artifact"
    );
    assert!(
        serde_json::to_value(facts)
            .unwrap()
            .get("artifacts")
            .is_none(),
        "omit the field rather than emitting [] under schema minItems=1"
    );
    assert!(facts.vocab_size.is_some());
    assert!(
        !facts
            .special_tokens
            .as_ref()
            .unwrap()
            .eos_token_id
            .is_empty()
    );
    assert_eq!(
        prepared.model_directory().tokenizer_asset.path,
        path.canonicalize().unwrap(),
        "the retained asset identifies the actual canonical source, including filesystem aliases"
    );
    assert_eq!(
        prepared.model_directory().tokenizer_asset.format,
        format,
        "the actual asset's explicit representation must not be erased"
    );
    if path.file_name().is_some_and(|name| name != "source.gguf") {
        assert!(
            !path.parent().unwrap().join("source.gguf").exists(),
            "no phantom relative tokenizer file"
        );
    }
}

fn assert_no_generated_key_mask(prepared: &PreparedModel) {
    let abi = prepared
        .inference_metadata()
        .and_then(InferenceMetadata::decoder_io)
        .unwrap();
    assert_eq!(abi.attention_mask_input, None);
    let graph = prepared.execution_graph(prepared.import().unwrap());
    assert!(
        !graph
            .inputs()
            .iter()
            .any(|&id| graph.value(id).name.as_deref() == Some("attention_mask"))
    );
    let mut readers = 0;
    for node in graph
        .nodes()
        .values()
        .filter(|node| node.op_type == "Attention")
    {
        readers += 1;
        assert_eq!(node.inputs()[3], None);
        assert_eq!(node.attr("is_causal").and_then(|a| a.as_int()), Some(1));
    }
    assert!(readers > 0);
}

fn shared_import_authority() -> Arc<crate::ResourceManager> {
    let resources = crate::ResourceManager::new(ResourceLimit::Bytes(128 * 1024 * 1024));
    resources.host_authority(256 * 1024 * 1024, 0).unwrap();
    Arc::new(resources)
}

fn package_token(prepared: &PreparedModel, path: &std::path::Path, prompt: &[u32]) -> u32 {
    use crate::engine::{GgufExport, GgufTarget, import_gguf};
    use crate::pipeline::program::Budget;
    let GgufExport::Programs(product) = import_gguf(
        path,
        prepared.import().unwrap().mapping.clone(),
        GgufTarget::Package("decoder.onnx"),
    )
    .unwrap() else {
        panic!("expected a program")
    };
    let mut model =
        crate::application::ApplicationModel::from_product(&product, config(), None).unwrap();
    let mut generator = model.generator("generate").unwrap();
    let result = generator
        .generate(
            prompt,
            1,
            Default::default(),
            Budget {
                bytes: 1 << 22,
                instructions: 100,
                events: 0,
            },
            &|| false,
        )
        .unwrap();
    assert_eq!(result.consumed, prompt.len());
    assert_eq!(result.selected.len(), 1);
    result.selected[0]
}

fn host_plugin(directory: &std::path::Path) -> crate::NativeDecodeDevice {
    // Preparation proves the original source and placement without loading an
    // execution image. The actual selected plugin is validated at load time.
    let library = directory.join("plugin-image.dylib");
    std::fs::write(&library, []).unwrap();
    crate::NativeDecodeDevice::Plugin {
        library,
        registration_name: None,
        session_options: Default::default(),
        provider_name: "test-plugin".into(),
        require_full_graph: false,
        dimension_overrides: vec![],
        plugin_host_resources: Some(crate::NativePluginHostResources::Arenas(
            crate::NativePluginHostArenaCapacities {
                weights: nxrt_ep_api::CapacityRange::exact(1 << 20),
                session_workspace: nxrt_ep_api::CapacityRange::exact(1 << 20),
                step_workspace: nxrt_ep_api::CapacityRange::exact(1 << 20),
            },
        )),
    }
}

#[allow(
    dead_code,
    reason = "The shared oracle fixture also covers other decoders."
)]
mod windowed_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/gguf_decoder_oracle.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_decoder_bare_source.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/gguf_windowed_image.rs"
    ));
}

#[cfg(feature = "native-cuda")]
fn original_windowed_cuda_fixture() -> anyhow::Result<(EngineConfig, std::path::PathBuf, Vec<u8>)> {
    use std::{num::NonZeroUsize, path::PathBuf};

    let root = PathBuf::from(
        std::env::var_os("OMNI_CONTROL_ROOT")
            .context("provide hash-verified original Omni assets")?,
    );
    let decoder = root.join("model.gguf");
    let image = std::fs::read(root.join("red.png"))?;
    let mut policy = EngineConfig {
        decode_backend: EngineDecodeBackend::Native,
        native_device: Some(crate::NativeDecodeDevice::Cuda { index: Some(0) }),
        context_limit: NonZeroUsize::new(2048),
        mmproj: Some(GgufSourceSelection::Discover(root.join("projector.gguf"))),
        ..Default::default()
    };
    policy.gguf_import.kv_storage = ImportedKvStorage::Float32;
    policy.gguf_import.windowed_cuda_image_max_peak_kv_bytes = NonZeroUsize::new(96 << 20);
    policy.limits.vram_limit = ResourceLimit::Bytes(12 << 30);
    Ok((policy, decoder, image))
}

#[cfg(feature = "native-cuda")]
fn original_windowed_image_frame(
    prepared: &Arc<PreparedModel>,
    bytes: &[u8],
) -> anyhow::Result<crate::multimodal::windowed_image::PreparedWindowedChatImage> {
    use nxrt_model_io::{ChatMessage, TemplateContent, TemplateContentPart};

    let render = |image| {
        let mut message = ChatMessage::new("user", "");
        message.content = TemplateContent::Parts(vec![
            if image {
                TemplateContentPart::Image
            } else {
                TemplateContentPart::Text {
                    text: String::new(),
                }
            },
            TemplateContentPart::Text {
                text: "What is the main color of this image? Answer with the color name only."
                    .into(),
            },
        ]);
        prepared
            .chat_template()
            .context("missing original decoder template")?
            .render(&[message], None, true)
            .map_err(anyhow::Error::from)
    };
    let prompt = prepared.prepare_windowed_chat_prompt(&render(true)?, &render(false)?, 2046)?;
    assert_eq!(prompt.token_ids().len(), 37);
    assert_eq!(&prompt.token_ids()[14..16], &[151652, 151653]);
    prompt.bind_image(bytes.to_vec())
}

#[allow(dead_code)] // Shared canonical fixture also includes split/wire controls.
mod qwen4_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/qwen4exp_fixture.rs"
    ));
}

// Test-only physical split writer: preserve original wire types, dimensions,
// payload bytes and metadata. No decode, cast or numeric reference.
fn split_existing_fixture(original: &[u8]) -> [Vec<u8>; 3] {
    use nxrt_loader::GgufMetadataValue as V;
    fn value(v: V<'_>) -> Vec<u8> {
        match v {
            V::Uint8(n) => n.to_le_bytes().to_vec(),
            V::Int8(n) => n.to_le_bytes().to_vec(),
            V::Uint16(n) => n.to_le_bytes().to_vec(),
            V::Int16(n) => n.to_le_bytes().to_vec(),
            V::Uint32(n) => n.to_le_bytes().to_vec(),
            V::Int32(n) => n.to_le_bytes().to_vec(),
            V::Uint64(n) => n.to_le_bytes().to_vec(),
            V::Int64(n) => n.to_le_bytes().to_vec(),
            V::Float32(n) => n.to_le_bytes().to_vec(),
            V::Float64(n) => n.to_le_bytes().to_vec(),
            V::Bool(n) => vec![u8::from(n)],
            V::String(s) => split_wire::string(s),
            V::Array(a) => {
                let mut bytes = a.element_type().wire_type().to_le_bytes().to_vec();
                bytes.extend((a.len() as u64).to_le_bytes());
                for item in a.iter() {
                    bytes.extend(value(item.unwrap()))
                }
                bytes
            }
        }
    }
    let views = nxrt_loader::gguf_views(original).unwrap();
    let index = nxrt_loader::gguf_index(original, original.len() as u64).unwrap();
    // Canonical metadata parsing supplies validated exact scalar/array lengths.
    // Only tensor descriptor wire codes must be retained separately: dtype or
    // packed-format inference must not replace the actual original GGML code.
    assert_eq!(
        u64::from_le_bytes(original[16..24].try_into().unwrap()) as usize,
        views.metadata.len()
    );
    let mut cursor = 24
        + views
            .metadata
            .iter()
            .map(|(key, fact)| 8 + key.len() + 4 + value(*fact).len())
            .sum::<usize>();
    fn read<const N: usize>(bytes: &[u8], cursor: &mut usize) -> [u8; N] {
        let end = cursor.checked_add(N).unwrap();
        let data = bytes.get(*cursor..end).unwrap().try_into().unwrap();
        *cursor = end;
        data
    }
    let mut tensors = Vec::with_capacity(index.tensors.len());
    for _ in 0..index.tensors.len() {
        let length = usize::try_from(u64::from_le_bytes(read(original, &mut cursor))).unwrap();
        let end = cursor.checked_add(length).unwrap();
        let name = std::str::from_utf8(&original[cursor..end])
            .unwrap()
            .to_owned();
        cursor = end;
        let rank = u32::from_le_bytes(read(original, &mut cursor));
        let mut shape = (0..rank)
            .map(|_| u64::from_le_bytes(read(original, &mut cursor)))
            .collect::<Vec<_>>();
        shape.reverse(); // Canonical fixture writer accepts row-major dimensions.
        let code = u32::from_le_bytes(read(original, &mut cursor));
        let _original_relative_offset = u64::from_le_bytes(read(original, &mut cursor));
        let descriptor = &index.tensors[&name];
        let storage = &descriptor.storage;
        let bytes = original[storage.offset..storage.offset + storage.bytes].to_vec();
        assert_eq!(
            bytes, views.tensors[&name].data,
            "original payload byte authority"
        );
        tensors.push((name, code, shape, bytes));
    }
    let split = |n: u16| {
        vec![
            ("split.no".into(), 2, n.to_le_bytes().to_vec()),
            ("split.count".into(), 2, 3u16.to_le_bytes().to_vec()),
            (
                "split.tensors.count".into(),
                5,
                (tensors.len() as i32).to_le_bytes().to_vec(),
            ),
        ]
    };
    let mut facts = views
        .metadata
        .into_iter()
        .map(|(key, v)| (key.into(), v.wire_type(), value(v)))
        .collect::<Vec<_>>();
    facts.extend(split(0));
    let middle = tensors.len() / 2;
    let members = [
        split_wire::container(&facts, &[]),
        split_wire::container(&split(1), &tensors[..middle]),
        split_wire::container(&split(2), &tensors[middle..]),
    ];
    let mut seen = std::collections::BTreeSet::new();
    for bytes in &members {
        let split_views = nxrt_loader::gguf_views(bytes).unwrap();
        let split_index = nxrt_loader::gguf_index(bytes, bytes.len() as u64).unwrap();
        for (name, tensor) in split_views.tensors {
            assert!(
                seen.insert(name.clone()),
                "one original tensor belongs to one shard"
            );
            let source = &views.tensors[&name];
            assert_eq!(tensor.dtype, source.dtype, "original dtype {name}");
            assert_eq!(tensor.shape, source.shape, "original physical shape {name}");
            assert_eq!(
                tensor.packed_format, source.packed_format,
                "original packed encoding {name}"
            );
            assert_eq!(tensor.data, source.data, "original raw payload {name}");
            assert_eq!(
                split_index.tensors[&name].decoded_shape, index.tensors[&name].decoded_shape,
                "original logical shape {name}"
            );
        }
    }
    assert_eq!(seen.len(), index.tensors.len());
    members
}

mod split_wire {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/build_gguf_lora.rs"
    ));
}

#[allow(dead_code)]
mod context_mixed_fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/qwen4exp_mixed_fixture.rs"
    ));
}

include!("prepared_gguf_lora_tests.rs");

include!("prepared_gguf_packed_lora_tests.rs");

mod hybrid_engine_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/qwen35_fixture.rs"
    ));
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../onnx-gguf-importer/tests/support/qwen3next_source.rs"
    ));
}

fn check_prepared_hybrid_native_engine(fixture: hybrid_engine_source::Fixture) {
    let kernel = fixture.kernel;
    let original = fixture.bytes();
    let wrapped = fixture.bytes_with_tokenizer();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("original.gguf");
    std::fs::write(&path, &wrapped).unwrap();
    let mut policy = config();
    policy.context_limit = std::num::NonZeroUsize::new(6);
    let prepared =
        Engine::prepare_model_source(&path, &policy, None, ModelLoadControl::uncancelled())
            .unwrap();
    nxrt_metadata::validate(prepared.inference_metadata().unwrap()).unwrap();
    let imported = prepared.import().unwrap();
    assert_eq!(imported.source_context, 19);
    assert_eq!(imported.effective_context, 6);
    assert_eq!(imported.sources[0].mapping().bytes(), wrapped.as_slice());
    let mut mismatch = policy.clone();
    mismatch.context_limit = std::num::NonZeroUsize::new(7);
    let error = match Engine::from_prepared(prepared.clone(), mismatch) {
        Ok(_) => panic!("changed effective context must refuse stale capability"),
        Err(error) => error,
    };
    assert!(format!("{error:#}").contains("effective context"));
    let ids = [1u32, 3, 2, 5, 4, 2];
    let scalar_ids = ids.map(i64::from);
    let positions = [0i64, 1, 2, 3, 4, 5];
    for chunks in [vec![6usize], vec![2, 1, 2, 1]] {
        let mut engine = Engine::from_prepared(prepared.clone(), policy.clone()).unwrap();
        let mut end = 0;
        for count in chunks {
            let start = end;
            end += count;
            let native = engine.native_decode_session_mut().unwrap();
            assert!(native.has_recurrent_state_public());
            assert_eq!(native.current_len(), start);
            let actual = native.decode(&ids[start..end], start).unwrap();
            assert_eq!(native.current_len(), end);
            let expected = fixture.expected(&scalar_ids[..end], &positions[..end], false);
            near(
                &actual.iter().flatten().copied().collect::<Vec<_>>(),
                &expected["logits"][start * 7..],
                "real Native Engine whole/cached original hybrid logits",
            );
            let memory = engine.governor.memory().clone();
            let snapshot = engine
                .native_decode_session_mut()
                .unwrap()
                .snapshot_past()
                .unwrap();
            let layout = snapshot
                .portable_layout(crate::NativeStateFileLimits::default(), &memory)
                .unwrap();
            let description = serde_json::to_value(&layout).unwrap();
            let conv = description["past"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|entry| entry["name"].as_str().unwrap().ends_with("gdn_conv"))
                .collect::<Vec<_>>();
            assert_eq!(
                conv.len(),
                3,
                "every original GDN layer has explicit conv carry even for zero history"
            );
            for entry in conv {
                assert_eq!(entry["shape"], serde_json::json!([1, 40, kernel - 1]));
                assert_eq!(entry["dtype"], serde_json::json!(1));
            }
        }
        let native = engine.native_decode_session_mut().unwrap();
        native.reset().unwrap();
        assert_eq!(native.current_len(), 0);
        let actual = native.decode(&ids, 0).unwrap();
        assert_eq!(native.current_len(), 6);
        near(
            &actual.iter().flatten().copied().collect::<Vec<_>>(),
            &fixture.expected(&scalar_ids, &positions, false)["logits"],
            "Native Engine reset reinitializes empty/fixed mixed carries",
        );
    }
    assert_eq!(std::fs::read(&path).unwrap(), wrapped);
    assert_eq!(fixture.bytes(), original);
}

include!("prepared_dense_frontends_tests.rs");
include!("prepared_position_history_tests.rs");

#[path = "prepared_import_tests/audio.rs"]
mod audio;
#[path = "prepared_import_tests/conditioned.rs"]
mod conditioned;
#[path = "prepared_import_tests/context.rs"]
mod context;
#[path = "prepared_import_tests/kv.rs"]
mod kv;
#[path = "prepared_import_tests/mappings.rs"]
mod mappings;
#[path = "prepared_import_tests/metadata.rs"]
mod metadata;
#[path = "prepared_import_tests/multimodal.rs"]
mod multimodal;
#[path = "prepared_import_tests/precision.rs"]
mod precision;
#[path = "prepared_import_tests/vocabulary.rs"]
mod vocabulary;
#[path = "prepared_import_tests/windowed.rs"]
mod windowed;
