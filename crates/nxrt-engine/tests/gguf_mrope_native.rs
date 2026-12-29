//! Opt-in Native MRoPE decoder and windowed image request tests. No serving
//! route or waveform preprocessing is invoked.

use nxrt_engine::multimodal::positions::{MropeCursor, MropePositions, MropeSpan};
use nxrt_engine::{
    Engine, EngineConfig, GenerateOptions, GeneratePrompt, GenerateRequest, GgufImportPolicy,
    ImportedKvStorage, LogprobSource, ModelLoadControl, NativeDecodeDevice, logits::LogitBias,
    multimodal::windowed_image::WindowedImageInput,
};
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, OpenedWeightSource};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_model_io::gguf_source::GgufSourceSelection;
use nxrt_preprocess::image::ImageGridPlan;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_gguf_importer::{self as gguf, BuildOptions};
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[allow(
    dead_code,
    reason = "The shared decoder oracle covers other architectures."
)]
mod oracle {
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
use oracle::{Fixture, IMAGE_TEMPLATE};

const SECTIONS: [u32; 4] = [2, 1, 3, 0];
const SWAPPED_CONFIG: &[u8] =
    br#"{"thinker_config":{"vision_start_token_id":4,"vision_end_token_id":3}}"#;

#[derive(Debug)]
struct MapFixture;
impl ExternalMappingAdmission for MapFixture {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(Self))
    }
}

fn with_source(
    bytes: &[u8],
    run: impl FnOnce(&AdmittedGgufGroup<'_>, KeyedWeightFile, Arc<MapFixture>),
) {
    let dir = tempfile::tempdir().unwrap();
    let name = "qwen2vl.gguf";
    std::fs::write(dir.path().join(name), bytes).unwrap();
    let policy = Arc::new(MapFixture);
    let source = OpenedWeightSource::open_confined(dir.path(), name, name)
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || Ok(()))
            .unwrap();
    run(&group, KeyedWeightFile::gguf_source(source.clone()), policy);
}

fn opts() -> BuildOptions {
    BuildOptions {
        sequence_source: nxrt_metadata::SequenceInputKind::InputsEmbeds,
        context_limit: None,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 2000,
        max_inline_bytes: 64 * 1024,
    }
}

fn count(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn fixture() -> Fixture {
    let mut fixture = Fixture::with_vocab(24, vec![12, 12], 8);
    fixture.rotary_split_half = true;
    fixture
}

fn run_rows(
    session: &mut InferenceSession,
    fixture: &Fixture,
    ids: &[usize],
    positions: &MropePositions,
    past: &[Tensor],
) -> Vec<Tensor> {
    let embeddings: Vec<_> = ids
        .iter()
        .flat_map(|id| {
            let first = id * fixture.hidden;
            fixture.weights["token_embd.weight"][first..first + fixture.hidden]
                .iter()
                .copied()
        })
        .collect();
    let embeddings = Tensor::from_f32(&[1, ids.len(), fixture.hidden], &embeddings).unwrap();
    let coordinates = Tensor::from_i64(&positions.shape(), positions.ids()).unwrap();
    let names: Vec<_> = (0..fixture.head_dims.len())
        .flat_map(|layer| {
            [
                format!("past_key_values.{layer}.key"),
                format!("past_key_values.{layer}.value"),
            ]
        })
        .collect();
    let mut inputs = vec![
        ("inputs_embeds", &embeddings),
        ("position_ids", &coordinates),
    ];
    inputs.extend(names.iter().map(String::as_str).zip(past));
    session.run(&inputs).unwrap()
}

fn coordinates(positions: &MropePositions) -> Vec<[i64; 3]> {
    let rows = positions.shape()[2];
    (0..rows)
        .map(|row| std::array::from_fn(|axis| positions.ids()[axis * rows + row]))
        .collect()
}

fn assert_logits(tensor: &Tensor, expected: &[f32]) {
    let actual = tensor.to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= 0.00015 * (1. + b.abs()),
            "logit {index}: Native {a}, scalar {b}"
        );
    }
}

#[test]
fn qwen2vl_mrope_prefill_logits_and_kv_continuation_match_scalar_reference() {
    let fixture = fixture();
    with_source(
        &fixture.qwen2vl_container(Some(&SECTIONS)),
        |group, weights, policy| {
            let built = gguf::build_mrope(group, opts()).unwrap();
            let ordinary = gguf::build(group, opts()).unwrap();
            let position_shape = |model: &nxrt_mobius::models::decoder::BuiltModel| {
                model
                    .graph_info()
                    .unwrap()
                    .inputs
                    .into_iter()
                    .find(|port| port.name == "position_ids")
                    .unwrap()
                    .dimensions
            };
            assert_eq!(position_shape(&ordinary), [None, None]);
            assert_eq!(position_shape(&built), [Some(3), None, None]);
            let mut session = InferenceSession::builder()
                .model_graph_with_keyed_weights(built.graph, vec![weights])
                .external_weight_mapping_admission(policy)
                .device(DevicePreference::Cpu)
                .build()
                .unwrap();
            let plan = ImageGridPlan::from_resized_dimensions((112, 84), 14, 2).unwrap();
            let prefill = MropeCursor::default()
                .append(
                    &[
                        MropeSpan::Text(count(3)),
                        MropeSpan::StillImage(plan),
                        MropeSpan::Text(count(2)),
                        MropeSpan::ProjectedAudio(count(2)),
                        MropeSpan::Text(count(2)),
                    ],
                    count(64),
                )
                .unwrap();
            let suffix = prefill
                .continuation()
                .append(&[MropeSpan::Text(count(2))], count(64))
                .unwrap();
            let rows = prefill.continuation().kv_rows();
            assert_eq!(
                (rows, prefill.continuation().next_rotary_position()),
                (21, 13)
            );
            assert_eq!(suffix.ids(), [13, 14].repeat(3));
            let ids: Vec<_> = (0..rows + 2)
                .map(|i| (i * 3 + i / 2) % fixture.vocab)
                .collect();
            let empty: Vec<_> = fixture
                .head_dims
                .iter()
                .flat_map(|&width| {
                    (0..2).map(move |_| Tensor::from_f32(&[1, 1, 0, width], &[]).unwrap())
                })
                .collect();
            let first = run_rows(&mut session, &fixture, &ids[..rows], &prefill, &empty);
            assert_eq!(first[0].shape, [1, rows, fixture.vocab]);
            assert_eq!(session.outputs()[1].name, "last_hidden_state");
            let present = &first[2..];
            assert_eq!(present.len(), empty.len());
            assert!(present.iter().all(|t| t.shape[2] == rows));
            let second = run_rows(&mut session, &fixture, &ids[rows..], &suffix, present);
            assert_eq!(second[0].shape, [1, 2, fixture.vocab]);
            assert!(second[2..].iter().all(|t| t.shape[2] == rows + 2));
            let mut axes = coordinates(&prefill);
            axes.extend(coordinates(&suffix));
            let pair_axis = |pair| match pair {
                0 | 1 => 0,
                2 => 1,
                _ => 2,
            };
            let oracle = fixture
                .reference_with_coordinates(&ids, 1., 1, |row, pair| axes[row][pair_axis(pair)]);
            let prefix_logits = rows * fixture.vocab;
            assert_logits(&first[0], &oracle["logits"][..prefix_logits]);
            assert_logits(&second[0], &oracle["logits"][prefix_logits..]);
            for (tensor, metadata) in second[2..].iter().zip(&session.outputs()[2..]) {
                assert_logits(tensor, &oracle[&metadata.name]);
            }

            let collapsed = fixture.reference_with_coordinates(&ids, 1., 1, |row, _| axes[row][0]);
            let wrong_cursor = fixture.reference_with_coordinates(&ids, 1., 1, |row, pair| {
                if row < rows {
                    axes[row][pair_axis(pair)]
                } else {
                    row as i64
                }
            });
            for control in [collapsed, wrong_cursor] {
                assert!(
                    control["logits"][prefix_logits..]
                        .iter()
                        .zip(&oracle["logits"][prefix_logits..])
                        .any(|(a, b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
                    "fixture must detect collapsed axes and continuation using KV length instead of the rotary cursor"
                );
            }
        },
    );
}

#[test]
fn qwen2vl_mrope_requires_declared_sections_without_changing_linear_build() {
    let fixture = fixture();
    for (sections, diagnostic) in [
        (None, "declare the three"),
        (Some(&[2, 1][..]), "expected three axis sections"),
        (Some(&[2, 1, 2][..]), "cover the 6 frequency pairs"),
        (Some(&[2, 1, 2, 1][..]), "fourth section must be zero"),
    ] {
        let bytes = fixture.qwen2vl_container(sections);
        with_source(&bytes, |group, _, _| {
            let Err(error) = gguf::build_mrope(group, opts()) else {
                panic!("unexpected admission of {sections:?}");
            };
            let message = error.to_string();
            assert!(
                message.contains("rope.dimension_sections") && message.contains(diagnostic),
                "{message}"
            );
            if sections.is_none() {
                let linear = gguf::build(group, opts()).unwrap();
                let io = linear.graph_info().unwrap();
                assert_eq!(
                    io.inputs
                        .iter()
                        .find(|port| port.name == "position_ids")
                        .unwrap()
                        .dimensions
                        .len(),
                    2
                );
            }
        });
    }
}

fn image_engine(
    decoder: &[u8],
    projector: &[u8],
    peak: usize,
) -> anyhow::Result<(tempfile::TempDir, Engine)> {
    let root = tempfile::tempdir()?;
    let model = root.path().join("decoder.gguf");
    let vision = root.path().join("mmproj.gguf");
    std::fs::write(&model, decoder)?;
    std::fs::write(&vision, projector)?;
    std::fs::write(root.path().join("config.json"), SWAPPED_CONFIG)?;
    let config = EngineConfig {
        native_device: Some(NativeDecodeDevice::Cpu),
        mmproj: Some(GgufSourceSelection::Discover(vision)),
        context_limit: Some(count(14)),
        gguf_import: GgufImportPolicy {
            kv_storage: ImportedKvStorage::Float32,
            packed_activation_arithmetic: nxrt_engine::ArithmeticPreference::FLOAT32,
            windowed_image_max_peak_kv_bytes: Some(count(peak)),
            ..Default::default()
        },
        ..Default::default()
    };
    let prepared =
        Engine::prepare_model_source(&model, &config, None, ModelLoadControl::uncancelled())?;
    Ok((root, Engine::from_prepared(prepared, config)?))
}

#[test]
fn windowed_image_requires_an_unambiguous_decoder_owned_template() {
    let fixture = fixture();
    let projector = oracle::windowed_projector(fixture.hidden);
    for (template, expected) in [
            (None, "require decoder-owned tokenizer.chat_template"),
            (
                Some(IMAGE_TEMPLATE.replace("c<image>d", "")),
                "rendered 0 tokens",
            ),
            (
                Some(IMAGE_TEMPLATE.replace("c<image>d", "ccd")),
                "conflicting image roles",
            ),
            (
                Some(IMAGE_TEMPLATE.replace("c<image>d", "[EOS]<image>d")),
                "collides with a different decoder token role",
            ),
            (
                Some(format!("<image>{IMAGE_TEMPLATE}")),
                "reserved image token ID 7 in the empty text control",
            ),
            (
                Some(
                    "{% for part in messages[0].content %}{% if loop.length == 3 and loop.index == 2 %}c<image>d{% endif %}{{ part.text }}{% endfor %}"
                        .into(),
                ),
                "only for a typed image, not the empty text control",
            ),
        ] {
            let decoder =
                fixture.qwen2vl_container_with_template(Some(&SECTIONS), template.as_deref());

        let Err(error)=image_engine(&decoder,&projector,16*1024) else {panic!("invalid template must not allow image dispatch")};
        assert!(format!("{error:#}").contains(expected),"{error:#}");
    }
}

#[test]
fn windowed_image_requests_keep_physical_and_rotary_continuation_separate() -> anyhow::Result<()> {
    let fixture = fixture();
    let decoder = fixture.qwen2vl_container(Some(&SECTIONS));
    let projector = oracle::windowed_projector(fixture.hidden);
    let image = include_bytes!("../../nxrt-preprocess/tests/fixtures/clip_pillow/downsample.png");
    let prefix = [1, 2, 3, 4, 5];
    let request = |ids: &[u32], max_new_tokens| GenerateRequest {
        prompt: GeneratePrompt::TokenIds(ids.to_vec()),
        options: GenerateOptions {
            max_new_tokens,
            greedy: true,
            stop_on_eos: false,
            logit_bias: [3, 4, 7].map(|id| (id, LogitBias::Ban)).into(),
            top_logprobs: Some(fixture.vocab),
            logprob_source: LogprobSource::Model,
            ..Default::default()
        },
    };
    let run = |engine: &mut Engine, ids: &[u32], n, insert_at, encoded: &[u8]| {
        engine.generate_windowed_cpu(
            request(ids, n),
            Some(WindowedImageInput { encoded, insert_at }),
            None,
        )
    };
    // Two layers with one key and value each, 12 FP32 elements per row.
    let (_dir, mut tight) = image_engine(&decoder, &projector, 10 * 192)?;
    let err = run(&mut tight, &prefix, 1, 3, &image[..image.len() / 2]).unwrap_err();
    assert!(
        format!("{err:#}").contains("requests 2112 bytes"),
        "{err:#}"
    );
    let (_dir, mut engine) = image_engine(&decoder, &projector, 24 * 192)?;
    for (ids, insertion) in [
        (&prefix[..], 2),
        (&[1, 2, 4, 3, 5], 3),
        (&[3, 2, 3, 4, 5], 3),
        (&[1, 2, 6, 4, 5], 3),
        (&[7, 2, 3, 4, 5], 3),
    ] {
        let err = run(&mut engine, ids, 1, insertion, image).unwrap_err();
        assert!(
            format!("{err:#}").contains("exactly one start/end pair"),
            "{err:#}"
        );
    }
    let oversized = vec![0; nxrt_engine::multimodal::MAX_ENCODED_MEDIA_BYTES + 1];
    let err = run(&mut engine, &prefix, 1, 3, &oversized).unwrap_err();
    assert!(format!("{err:#}").contains("input budget"), "{err:#}");
    let err = run(&mut engine, &[1, 2, 3, 4, 5, 1, 1, 1, 1], 1, 3, image).unwrap_err();
    assert!(
        format!("{err:#}").contains("15 physical decoder rows"),
        "{err:#}"
    );
    for id in [3, 4, 7] {
        let err = engine
            .generate_windowed_cpu(request(&[6, id], 1), None, None)
            .unwrap_err();
        assert!(
            format!("{err:#}").contains("reserved image token"),
            "{err:#}"
        );
    }
    // 13 replacement and 12 live rows exceed the cap. A subsequent shorter
    // request on the same worker must still succeed.
    let err = run(&mut engine, &prefix, 3, 3, image).unwrap_err();
    assert!(
        format!("{err:#}").contains("requests 4800 bytes"),
        "{err:#}"
    );
    let (_dir, mut worker) = image_engine(&decoder, &projector, 25 * 192)?;
    let split = run(&mut worker, &prefix, 3, 3, image)?;
    assert_eq!(split.timings.as_ref().unwrap().prompt_tokens, 11);
    let mut replay = prefix.to_vec();
    replay.extend_from_slice(&split.token_ids.as_slice()[..2]);
    let full = run(&mut engine, &replay, 1, 3, image)?;
    assert_eq!(full.timings.as_ref().unwrap().prompt_tokens, 13);
    assert_eq!(split.token_ids.as_slice()[2], full.token_ids.as_slice()[0]);
    let scores = |result: &nxrt_engine::GenerateResult| {
        let mut values = vec![f32::NAN; fixture.vocab];
        for (token, score) in result
            .logprobs
            .as_ref()
            .unwrap()
            .iter()
            .last()
            .unwrap()
            .top()
            .iter()
        {
            values[token as usize] = score;
        }
        values
    };
    assert_logits(
        &Tensor::from_f32(&[fixture.vocab], &scores(&split))?,
        &scores(&full),
    );
    Ok(())
}
