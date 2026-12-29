#[path = "support/cpu_for_test.rs"]
mod cpu_for_test;
#[allow(dead_code)]
#[path = "../../nxrt-mobius/tests/support/quality.rs"]
mod quality;
use cpu_for_test::cpu_for_test;
use nxrt_ir::{Attribute, DataType, Graph, WeightRef};
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, OpenedWeightSource, WeightStore};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_metadata::{
    ComponentImplementation, MetadataBuilder, ModelCapabilities, ShapeRecurrence, StatePortRole,
    StateUpdate, TensorDimension, TokenFacts, decoder_workflow::DECODER_COMPONENT,
};
use nxrt_mobius::{
    assembly::ModelAssembly, component::ComponentArtifact, metadata::declare_decoder_metadata,
};
use nxrt_session::{InferenceSession, Tensor};
use onnx_gguf_importer::BuildOptions;
use onnx_transformers_importer::{
    ArchitectureResolvers, ImportOptions, ImportedCheckpoint, import_checkpoint,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

#[path = "support/cohere_asr_v2_subsampler_native.rs"]
mod cohere_asr_v2_subsampler;
#[path = "support/cohere_compass_native.rs"]
mod cohere_compass;
#[path = "support/dense_history.rs"]
mod dense_history;
#[path = "support/fun_asr_nano_native.rs"]
mod fun_asr_nano;
#[path = "support/learned_decoder_native.rs"]
mod learned_decoder;
#[path = "support/lilt_native.rs"]
mod lilt;
#[path = "support/llava_onevision15_native.rs"]
mod llava_onevision15;
#[path = "support/lxmert_native.rs"]
mod lxmert;
#[path = "support/mistral_large4_indexer_native.rs"]
mod mistral_large4_indexer;
#[path = "support/moonshine_streaming_native.rs"]
mod moonshine_streaming;
#[path = "support/omniasr_audio_native.rs"]
mod omniasr_audio;
#[path = "support/ovis25_native.rs"]
mod ovis25;
#[path = "support/parakeet_native.rs"]
mod parakeet;
#[path = "support/qwen3_5_native.rs"]
mod qwen3_5;
#[path = "support/sam3_native.rs"]
mod sam3;
#[path = "support/superpoint_native.rs"]
mod superpoint;
#[path = "support/uvdoc_native.rs"]
mod uvdoc;
#[path = "support/vitpose_native.rs"]
mod vitpose;
#[path = "support/voxtral_realtime_text_native.rs"]
mod voxtral_realtime_text;

#[path = "support/gptj_native.rs"]
mod gptj;

#[path = "support/gpt_neox_native.rs"]
mod gpt_neox;

#[path = "support/falcon_native.rs"]
mod falcon;

#[path = "support/opt_native.rs"]
mod opt;

#[path = "support/opt_projected_native.rs"]
mod opt_projected;

#[path = "support/nemotron_native.rs"]
mod nemotron;

#[path = "support/cohere_native.rs"]
mod cohere;

#[path = "support/olmo3_native.rs"]
mod olmo3;

#[path = "support/mpt_native.rs"]
mod mpt;

#[path = "support/arcee_native.rs"]
mod arcee;

#[path = "support/olmoe_native.rs"]
mod olmoe;

#[path = "support/split_moe_native.rs"]
mod split_moe;

#[path = "support/granite_moe_native.rs"]
mod granite_moe;

#[path = "support/phi3_native.rs"]
mod phi3;

#[path = "support/glm_native.rs"]
mod glm;

#[path = "support/qwen2_moe_native.rs"]
mod qwen2_moe;

#[path = "support/apertus_native.rs"]
mod apertus;

#[path = "support/bloom_native.rs"]
mod bloom;

mod oracle {
    #![allow(
        dead_code,
        reason = "These tests use only the dense subset of the shared scalar oracle."
    )]
    include!("../../onnx-gguf-importer/tests/support/gguf_decoder_oracle.rs");
    include!("../../onnx-gguf-importer/tests/support/stablelm_source.rs");
    include!("../../onnx-gguf-importer/tests/support/gptneox_fixture.rs");
    include!("../../onnx-gguf-importer/tests/support/command_r_source.rs");
    include!("../../onnx-gguf-importer/tests/support/command_r_conditioning.rs");
    include!("../../onnx-gguf-importer/tests/support/arcee_source.rs");

    pub fn yarn_divisors(
        width: usize,
        upper: usize,
        base: f32,
        original: usize,
        factor: f32,
    ) -> Vec<f32> {
        let rotations = |turns: f64| {
            width as f64 * (original as f64 / (turns * std::f64::consts::TAU)).ln()
                / (2. * f64::from(base).ln())
        };
        let low = rotations(32.).floor().max(0.);
        let high = rotations(1.).ceil().min(upper as f64);
        let span = if low == high { 0.001 } else { high - low };
        (0..width / 2)
            .map(|band| {
                let blend = ((band as f64 - low) / span).clamp(0., 1.);
                (1. - blend + blend / f64::from(factor)).recip() as f32
            })
            .collect()
    }

    pub fn arcee(biased: bool, tied: bool) -> Fixture {
        let mut f = ArceeSource::new(24, 2, 8, 41, biased, tied, None).canonical;
        f.rotary_split_half = true;
        if biased {
            for i in 0..super::LAYERS {
                for (role, width) in [
                    ("attn_output", f.hidden),
                    ("ffn_up", 41),
                    ("ffn_down", f.hidden),
                ] {
                    f.add(format!("blk.{i}.{role}.bias"), &[width], false);
                }
            }
        }
        f
    }

    pub fn apertus() -> Fixture {
        let mut fixture = super::fixture();
        fixture.rotary_split_half = true;
        fixture.per_head_qk_norm = true;
        fixture.plain_mlp = true;
        fixture.plain_activation = Some(PlainActivation::XIelu);
        fixture
            .wire
            .retain(|(n, ..)| !n.contains(".ffn_gate.weight"));
        for layer in 0..super::LAYERS {
            for role in ["attn_q_norm", "attn_k_norm"] {
                fixture.add(format!("blk.{layer}.{role}.weight"), &[HEAD], true);
            }
            for (name, value, shape) in [
                ("alpha_p", 0.38 + 0.29 * layer as f32, &[1][..]),
                ("alpha_n", -0.46 + 0.76 * layer as f32, &[1][..]),
                ("beta", 0.32 + 0.28 * layer as f32, &[][..]),
                ("eps", -0.08 - 0.18 * layer as f32, &[][..]),
            ] {
                let role = format!("blk.{layer}.ffn_act.{name}");
                fixture.add(role.clone(), shape, false);
                fixture.weights.get_mut(&role).unwrap()[0] = value;
            }
        }
        fixture
    }

    pub fn gguf(fixture: &Fixture) -> Vec<u8> {
        let u32_fact = |name: &str, value: usize| {
            (
                format!("llama.{name}"),
                4,
                u32::try_from(value).unwrap().to_le_bytes().to_vec(),
            )
        };
        wire::container(
            &[
                ("general.architecture".into(), 8, wire::string("llama")),
                u32_fact("embedding_length", fixture.hidden),
                u32_fact("context_length", super::CONTEXT),
                u32_fact("block_count", fixture.head_dims.len()),
                u32_fact("attention.head_count", fixture.hidden / HEAD),
                u32_fact("attention.head_count_kv", fixture.kv_heads),
                u32_fact("feed_forward_length", 2 * fixture.hidden),
                u32_fact("rope.dimension_count", HEAD),
                (
                    "llama.attention.layer_norm_rms_epsilon".into(),
                    6,
                    1e-5f32.to_le_bytes().to_vec(),
                ),
            ],
            &fixture.wire,
        )
    }

    pub fn qwen(qwen3: bool, qwen3_bias: bool) -> Fixture {
        let mut fixture = super::fixture();
        fixture.rotary_split_half = true;
        // The scalar oracle starts from a base of 10,000; adjust it to 1,000,000.
        fixture.rotary_frequency_factors = Some(
            (0..HEAD / 2)
                .map(|pair| 100f32.powf(2. * pair as f32 / HEAD as f32))
                .collect(),
        );
        fixture.per_head_qk_norm = qwen3;
        if qwen3 {
            fixture.query_heads = Some(3);
        }
        for layer in 0..super::LAYERS {
            let query = fixture.query_heads.unwrap_or(fixture.hidden / HEAD) * HEAD;
            if qwen3 {
                for (role, shape) in [
                    ("attn_q", [query, fixture.hidden]),
                    ("attn_output", [fixture.hidden, query]),
                ] {
                    let name = format!("blk.{layer}.{role}.weight");
                    fixture.wire.retain(|(key, ..)| key != &name);
                    fixture.add(name, &shape, false);
                }
                for role in ["attn_q_norm", "attn_k_norm"] {
                    fixture.add(format!("blk.{layer}.{role}.weight"), &[HEAD], false);
                }
            }
            if !qwen3 || qwen3_bias {
                for (role, width) in [("attn_q", query), ("attn_k", HEAD), ("attn_v", HEAD)] {
                    fixture.add(format!("blk.{layer}.{role}.bias"), &[width], false);
                }
            }
            if qwen3_bias {
                fixture.add(
                    format!("blk.{layer}.attn_output.bias"),
                    &[fixture.hidden],
                    false,
                );
            }
        }
        fixture
    }

    pub fn bloom(tied: bool) -> Fixture {
        let hidden = super::HIDDEN;
        let heads = 3;
        let width = hidden / heads;
        let mut fixture = Fixture::new(hidden, vec![width; super::LAYERS]);
        fixture.kv_heads = heads;
        fixture.layer_norm = true;
        fixture.embedding_layer_norm = true;
        fixture.plain_mlp = true;
        fixture.feed_forward_width = Some(4 * hidden);
        fixture.layers_without_rotary = (0..super::LAYERS).collect();
        fixture.append_linear_bias = Some(vec![1. / 16., 1. / 256., 1. / 4.]);
        fixture.add("embedding_norm.weight".into(), &[hidden], false);
        fixture.add("embedding_norm.bias".into(), &[hidden], false);
        fixture.add("output_norm.bias".into(), &[hidden], false);
        if tied {
            fixture.wire.retain(|(n, ..)| n != "output.weight");
            fixture.weights.insert(
                "output.weight".into(),
                fixture.weights["token_embd.weight"].clone(),
            );
        }
        fixture.wire.retain(|(n, ..)| {
            ![
                "attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up", "ffn_down",
            ]
            .iter()
            .any(|role| n.ends_with(&format!(".{role}.weight")))
        });
        for layer in 0..super::LAYERS {
            let stem = format!("blk.{layer}");
            for role in ["attn_k", "attn_v"] {
                fixture.add(format!("{stem}.{role}.weight"), &[hidden, hidden], false);
            }
            for role in [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "attn_norm",
                "ffn_norm",
            ] {
                fixture.add(format!("{stem}.{role}.bias"), &[hidden], false);
            }
            fixture.add(
                format!("{stem}.ffn_up.weight"),
                &[4 * hidden, hidden],
                false,
            );
            fixture.add(
                format!("{stem}.ffn_down.weight"),
                &[hidden, 4 * hidden],
                false,
            );
            fixture.add(format!("{stem}.ffn_up.bias"), &[4 * hidden], false);
            fixture.add(format!("{stem}.ffn_down.bias"), &[hidden], false);
            for (suffix, cols, shape) in [
                ("weight", hidden, vec![3 * hidden, hidden]),
                ("bias", 1, vec![3 * hidden]),
            ] {
                let mut packed = Vec::new();
                for head in 0..heads {
                    for role in ["attn_q", "attn_k", "attn_v"] {
                        let start = head * width * cols;
                        let values = &fixture.weights[&format!("{stem}.{role}.{suffix}")];
                        packed.extend_from_slice(&values[start..start + width * cols]);
                    }
                }
                let name = format!("{stem}.attn_qkv.{suffix}");
                fixture.add(name.clone(), &shape, false);
                fixture.weights.insert(name, packed);
            }
        }
        fixture.wire.retain(|(n, ..)| {
            !["attn_q", "attn_k", "attn_v"]
                .iter()
                .any(|role| n.contains(&format!(".{role}.")))
        });
        fixture
    }

    pub fn granite(bias: bool) -> Fixture {
        let mut fixture = super::fixture();
        fixture.rotary_split_half = true;
        if bias {
            let hidden = fixture.hidden;
            for layer in 0..super::LAYERS {
                for (role, width) in [
                    ("attn_q", hidden),
                    ("attn_k", HEAD),
                    ("attn_v", HEAD),
                    ("attn_output", hidden),
                    ("ffn_gate", 2 * hidden),
                    ("ffn_up", 2 * hidden),
                    ("ffn_down", hidden),
                ] {
                    fixture.add(format!("blk.{layer}.{role}.bias"), &[width], false);
                }
            }
        }
        fixture
    }

    pub fn glm(sandwich: bool, biased: bool) -> Fixture {
        let hidden = 16;
        let head = 8;
        let mut fixture = Fixture::new(hidden, vec![head; super::LAYERS]);
        fixture.rotary_width = Some(head / 2);
        fixture.post_attention_norm = sandwich;
        fixture.post_ffn_norm = sandwich;
        for layer in 0..super::LAYERS {
            if biased {
                for (role, width) in [("attn_q", hidden), ("attn_k", head), ("attn_v", head)] {
                    fixture.add(format!("blk.{layer}.{role}.bias"), &[width], false);
                }
            }
            if sandwich {
                for role in ["post_attention_norm", "post_ffw_norm"] {
                    let name = format!("blk.{layer}.{role}.weight");
                    fixture.add(name.clone(), &[hidden], false);
                    for value in fixture.weights.get_mut(&name).unwrap() {
                        *value += 0.8;
                    }
                }
            }
        }
        fixture
    }

    pub fn starcoder2(bias: bool) -> Fixture {
        let mut fixture = Fixture::stablelm(false, false);
        fixture.rotary_width = None;
        fixture.plain_mlp = true;
        fixture.attention_window = bias.then_some(2);
        fixture
            .wire
            .retain(|(name, ..)| !name.ends_with("ffn_gate.weight"));
        let hidden = fixture.hidden;
        for layer in 0..super::LAYERS {
            if bias {
                for (role, width) in [
                    ("attn_output", hidden),
                    ("ffn_up", 2 * hidden),
                    ("ffn_down", hidden),
                ] {
                    fixture.add(format!("blk.{layer}.{role}.bias"), &[width], false);
                }
            } else {
                for role in ["attn_q", "attn_k", "attn_v"] {
                    let name = format!("blk.{layer}.{role}.bias");
                    fixture.wire.retain(|(key, ..)| key != &name);
                    fixture.weights.remove(&name);
                }
            }
        }
        fixture.wire.retain(|(name, ..)| name != "output.weight");
        fixture.weights.remove("output.weight");
        fixture
    }

    pub fn phi(tied: bool) -> Fixture {
        let mut fixture = Fixture::stablelm(true, false);
        fixture.plain_mlp = true;
        let hidden = fixture.hidden;
        for layer in 0..super::LAYERS {
            for (role, width) in [
                ("attn_output", hidden),
                ("ffn_up", 2 * hidden),
                ("ffn_down", hidden),
            ] {
                fixture.add(format!("blk.{layer}.{role}.bias"), &[width], false);
            }
        }
        fixture
            .wire
            .retain(|(name, ..)| !name.ends_with("ffn_gate.weight"));
        fixture.add("output.bias".into(), &[fixture.vocab], false);
        if tied {
            fixture.wire.retain(|(name, ..)| name != "output.weight");
            let embedding = fixture.weights["token_embd.weight"].clone();
            fixture.weights.insert("output.weight".into(), embedding);
        }
        fixture
    }

    pub fn gptj(tied: bool) -> Fixture {
        let mut fixture = phi(tied);
        fixture.rotary_split_half = false;
        if tied {
            fixture.rotary_width = None;
        }
        fixture.kv_heads = fixture.hidden / fixture.head_dims[0];
        let hidden = fixture.hidden;
        for layer in 0..super::LAYERS {
            for role in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                let name = format!("blk.{layer}.{role}.bias");
                fixture.wire.retain(|(key, ..)| key != &name);
                fixture.weights.remove(&name);
            }
            for role in ["attn_k", "attn_v"] {
                let name = format!("blk.{layer}.{role}.weight");
                fixture.wire.retain(|(key, ..)| key != &name);
                fixture.add(name, &[hidden, hidden], false);
            }
        }
        fixture
    }

    pub fn falcon(
        heads: usize,
        kv: usize,
        residual: ResidualLayout,
        bias: bool,
        tied: bool,
    ) -> Fixture {
        let width = 8;
        let hidden = heads * width;
        let mut f = Fixture::new(hidden, vec![width; super::LAYERS]);
        f.kv_heads = kv;
        f.residual_layout = residual;
        f.layer_norm = true;
        f.plain_mlp = true;
        f.rotary_split_half = true;
        for i in 0..super::LAYERS {
            for role in ["attn_k", "attn_v"] {
                let key = format!("blk.{i}.{role}.weight");
                f.wire.retain(|(n, ..)| n != &key);
                f.add(key, &[kv * width, hidden], false);
            }
            f.add(format!("blk.{i}.attn_norm.bias"), &[hidden], false);
            if residual == ResidualLayout::ParallelSharedNorm {
                let key = format!("blk.{i}.ffn_norm.weight");
                f.weights.remove(&key);
                f.wire.retain(|(n, ..)| n != &key);
            } else {
                f.add(format!("blk.{i}.ffn_norm.bias"), &[hidden], false);
            }
            let gate = format!("blk.{i}.ffn_gate.weight");
            f.wire.retain(|(n, ..)| n != &gate);
            if bias {
                for (role, rows) in [
                    ("attn_q", hidden),
                    ("attn_k", kv * width),
                    ("attn_v", kv * width),
                    ("attn_output", hidden),
                    ("ffn_up", 2 * hidden),
                    ("ffn_down", hidden),
                ] {
                    f.add(format!("blk.{i}.{role}.bias"), &[rows], false);
                }
            }
        }
        f.add("output_norm.bias".into(), &[hidden], false);
        if tied {
            f.wire.retain(|(n, ..)| n != "output.weight");
            f.weights.insert(
                "output.weight".into(),
                f.weights["token_embd.weight"].clone(),
            );
        }
        f
    }

    pub fn cohere(layers: usize, qk_norm: bool, logit_scale: f32, base: f32) -> Fixture {
        let mut f = CommandRSource::new(CommandRSpec {
            hidden: 32,
            kv: 2,
            ff: 23,
            layers,
            rotary: 8,
            bias: qk_norm,
            qk_norm,
            defaults: false,
            logit_scale: Some(logit_scale),
        })
        .canonical;
        if qk_norm {
            let hidden = f.hidden;
            for i in 0..layers {
                f.add(format!("blk.{i}.attn_output.bias"), &[hidden], false);
            }
        }
        f.rotary_layer_parameters = Some(vec![(base, 1.); layers]);
        f
    }

    pub fn mpt(tied: bool, clip: Option<f32>, scale: Option<f32>) -> Fixture {
        let hidden = 24;
        let mut f = Fixture::new(hidden, vec![8; super::LAYERS]);
        f.kv_heads = 3;
        f.layer_norm = true;
        f.plain_mlp = true;
        f.plain_activation = Some(PlainActivation::GeluErf);
        f.layers_without_rotary = (0..super::LAYERS).collect();
        f.feed_forward_width = Some(4 * hidden);
        f.append_linear_bias = Some(vec![1. / 16., 1. / 256., 1. / 4.]);
        f.qkv_clip = clip;
        f.attention_scale = scale;
        for i in 0..super::LAYERS {
            for (role, shape) in [
                ("attn_k", [hidden, hidden]),
                ("attn_v", [hidden, hidden]),
                ("ffn_up", [4 * hidden, hidden]),
                ("ffn_down", [hidden, 4 * hidden]),
            ] {
                let key = format!("blk.{i}.{role}.weight");
                f.wire.retain(|(n, ..)| n != &key);
                f.add(key, &shape, false);
            }
            f.wire
                .retain(|(key, ..)| key != &format!("blk.{i}.ffn_gate.weight"));
        }
        if tied {
            f.wire.retain(|(key, ..)| key != "output.weight");
            f.weights.insert(
                "output.weight".into(),
                f.weights["token_embd.weight"].clone(),
            );
        }
        f
    }

    pub fn seed_oss(output_bias: bool) -> Fixture {
        let mut fixture = super::fixture();
        fixture.rotary_split_half = true;
        fixture.query_heads = Some(3);
        let query = 3 * HEAD;
        for layer in 0..super::LAYERS {
            for (role, shape) in [
                ("attn_q", [query, fixture.hidden]),
                ("attn_output", [fixture.hidden, query]),
            ] {
                let key = format!("blk.{layer}.{role}.weight");
                fixture.wire.retain(|(name, ..)| name != &key);
                fixture.add(key, &shape, false);
            }
            if output_bias {
                fixture.add(
                    format!("blk.{layer}.attn_output.bias"),
                    &[fixture.hidden],
                    false,
                );
            } else {
                for (role, width) in [("attn_q", query), ("attn_k", HEAD), ("attn_v", HEAD)] {
                    fixture.add(format!("blk.{layer}.{role}.bias"), &[width], false);
                }
            }
        }
        fixture
    }

    pub fn gemma2(explicit: bool) -> Fixture {
        let mut fixture = super::fixture();
        fixture.rotary_split_half = true;
        fixture.gelu_tanh = true;
        fixture.embedding_gain = (fixture.hidden as f64).sqrt() as f32;
        fixture.post_attention_norm = true;
        fixture.post_ffn_norm = true;
        fixture.attention_scale = Some(0.2);
        fixture.attention_softcap = (!explicit).then_some(0.3);
        fixture.final_softcap = (!explicit).then_some(0.4);
        fixture.layer_windows = Some(if explicit {
            vec![None, Some(2)]
        } else {
            vec![Some(2), None]
        });
        for layer in 0..super::LAYERS {
            for role in ["post_attention_norm", "post_ffw_norm"] {
                fixture.add(
                    format!("blk.{layer}.{role}.weight"),
                    &[fixture.hidden],
                    false,
                );
            }
        }
        fixture
    }

    pub fn gemma3(nested: bool) -> Fixture {
        let mut fixture = gemma2(true);
        fixture.per_head_qk_norm = true;
        fixture.attention_softcap = None;
        fixture.final_softcap = None;
        fixture.rotary_layer_parameters =
            Some(vec![(10000., if nested { 3. } else { 1. }), (1000000., 2.)]);
        fixture.layer_windows = Some(vec![Some(2), None]);
        for layer in 0..super::LAYERS {
            for role in ["attn_q_norm", "attn_k_norm"] {
                fixture.add(format!("blk.{layer}.{role}.weight"), &[HEAD], false);
            }
        }
        fixture
    }

    pub fn mixtral() -> Fixture {
        let mut fixture = super::fixture();
        fixture.rotary_split_half = true;
        let intermediate = 2 * fixture.hidden;
        grouped_experts(fixture, &[0, 1], intermediate, true)
    }

    pub fn qwen2_moe(layers: &[usize], width: usize, shared: usize, renormalize: bool) -> Fixture {
        let mut fixture = grouped_experts(qwen(false, false), layers, width, renormalize);
        fixture.routed_shared_width = Some(shared);
        fixture.routed_shared_gate = true;
        let hidden = fixture.hidden;
        for &layer in layers {
            for (role, shape) in [
                ("ffn_gate_shexp", [shared, hidden]),
                ("ffn_up_shexp", [shared, hidden]),
                ("ffn_down_shexp", [hidden, shared]),
                ("ffn_gate_inp_shexp", [1, hidden]),
            ] {
                fixture.add(format!("blk.{layer}.{role}.weight"), &shape, false);
            }
        }
        fixture
    }

    pub fn granite_moe_shared(fixture: &mut Fixture, width: usize) {
        fixture.routed_shared_width = Some(width);
        for layer in 0..super::LAYERS {
            fixture.add(
                format!("blk.{layer}.ffn_gate_up_shexp.weight"),
                &[2 * width, fixture.hidden],
                false,
            );
            fixture.add(
                format!("blk.{layer}.ffn_down_shexp.weight"),
                &[fixture.hidden, width],
                false,
            );
        }
    }

    pub fn grouped_experts(
        mut fixture: Fixture,
        layers: &[usize],
        intermediate: usize,
        renormalize: bool,
    ) -> Fixture {
        fixture.routed_experts = Some((3, 2));
        fixture.routed_layers = Some(layers.to_vec());
        fixture.renormalize_routed_weights = renormalize;
        let hidden = fixture.hidden;
        for &layer in layers {
            let stem = format!("blk.{layer}");
            fixture.wire.retain(|(name, ..)| {
                !["ffn_gate", "ffn_up", "ffn_down"]
                    .iter()
                    .any(|role| *name == format!("{stem}.{role}.weight"))
            });
            let gate = format!("{stem}.ffn_gate_exps.weight");
            let up = format!("{stem}.ffn_up_exps.weight");
            fixture.add(format!("{stem}.ffn_gate_inp.weight"), &[3, hidden], false);
            fixture.add(gate.clone(), &[3, intermediate, hidden], false);
            fixture.add(up.clone(), &[3, intermediate, hidden], false);
            fixture.add(
                format!("{stem}.ffn_down_exps.weight"),
                &[3, hidden, intermediate],
                false,
            );
            let block = intermediate * hidden;
            let stacked = fixture.weights[&gate]
                .chunks_exact(block)
                .zip(fixture.weights[&up].chunks_exact(block))
                .flat_map(|(gate, up)| gate.iter().chain(up).copied())
                .collect::<Vec<_>>();
            let bank = format!("{stem}.ffn_gate_up_exps.weight");
            fixture.wire.push((
                bank.clone(),
                0,
                vec![3, (2 * intermediate) as u64, hidden as u64],
                stacked
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            ));
            fixture.weights.insert(bank, stacked);
            fixture
                .wire
                .retain(|(name, ..)| *name != gate && *name != up);
        }
        fixture
    }

    pub fn olmoe(renormalize: bool) -> Fixture {
        let mut f = super::fixture();
        f.rotary_split_half = true;
        f.full_qk_norm = true;
        f.qkv_clip = Some(0.35);
        f.qkv_clip_after_qk_norm = true;
        for layer in 0..super::LAYERS {
            let q_width = f.hidden;
            let k_width = f.kv_heads * f.head_dims[layer];
            f.add(format!("blk.{layer}.attn_q_norm.weight"), &[q_width], true);
            f.add(format!("blk.{layer}.attn_k_norm.weight"), &[k_width], true);
        }
        grouped_experts(f, &[0, 1], 13, renormalize)
    }

    pub fn olmo2() -> Fixture {
        let mut fixture = super::fixture();
        fixture.rotary_split_half = true;
        fixture.query_heads = Some(4);
        fixture.kv_heads = 2;
        fixture.full_qk_norm = true;
        fixture.identity_pre_norm = true;
        fixture.post_attention_norm = true;
        fixture.post_ffn_norm = true;
        let hidden = fixture.hidden;
        for layer in 0..super::LAYERS {
            let stem = format!("blk.{layer}");
            for role in ["attn_norm", "ffn_norm"] {
                let name = format!("{stem}.{role}.weight");
                fixture.wire.retain(|(key, ..)| key != &name);
            }
            for (role, shape) in [
                ("attn_q", [4 * HEAD, hidden]),
                ("attn_k", [2 * HEAD, hidden]),
                ("attn_v", [2 * HEAD, hidden]),
                ("attn_output", [hidden, 4 * HEAD]),
            ] {
                let name = format!("{stem}.{role}.weight");
                fixture.wire.retain(|(key, ..)| key != &name);
                fixture.add(name, &shape, false);
            }
            for (role, width) in [
                ("attn_q_norm", 4 * HEAD),
                ("attn_k_norm", 2 * HEAD),
                ("post_attention_norm", hidden),
                ("post_ffw_norm", hidden),
            ] {
                fixture.add(format!("{stem}.{role}.weight"), &[width], false);
            }
        }
        fixture
    }

    pub fn exaone4(hybrid: bool) -> Fixture {
        let mut fixture = qwen(true, false);
        fixture.identity_pre_norm = true;
        fixture.post_attention_norm = true;
        fixture.post_ffn_norm = true;
        fixture.rotary_frequency_factors = Some(super::llama3_reference_divisors());
        if hybrid {
            fixture.layer_windows = Some(vec![Some(2), None]);
            fixture.layers_without_rotary = vec![1];
        }
        let hidden = fixture.hidden;
        for layer in 0..super::LAYERS {
            let stem = format!("blk.{layer}");
            for role in ["attn_norm", "ffn_norm"] {
                let name = format!("{stem}.{role}.weight");
                fixture.wire.retain(|(key, ..)| key != &name);
            }
            for role in ["post_attention_norm", "post_ffw_norm"] {
                fixture.add(format!("{stem}.{role}.weight"), &[hidden], false);
            }
        }
        fixture
    }

    const HEAD: usize = super::HEAD;
}

const HEAD: usize = 6;
const HIDDEN: usize = 12;
const LAYERS: usize = 2;
const CONTEXT: usize = 64;
const EMBEDDING: &str = "model.embed_tokens.weight";
const HEAD_KEY: &str = "lm_head.weight";
const Q: &str = "model.layers.0.self_attn.q_proj.weight";
const K: &str = "model.layers.0.self_attn.k_proj.weight";
const V: &str = "model.layers.0.self_attn.v_proj.weight";
const SINGLE: &str = "model.safetensors";
const INDEX: &str = "model.safetensors.index.json";
const SHARD_A: &str = "model-00001-of-00002.safetensors";
const SHARD_B: &str = "model-00002-of-00002.safetensors";
const ATOL: f32 = 0.00015;
const RTOL: f32 = 0.00015;

#[derive(Debug, Default)]
struct Admission {
    calls: AtomicUsize,
    live: Arc<AtomicUsize>,
}

#[derive(Debug)]
struct Lease(Arc<AtomicUsize>);

impl Drop for Lease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl ExternalMappingAdmission for Admission {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(Lease(self.live.clone())))
    }
}

fn config() -> Value {
    json!({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "hidden_size": HIDDEN, "intermediate_size": 2 * HIDDEN, "num_hidden_layers": LAYERS,
        "num_attention_heads": HIDDEN / HEAD, "num_key_value_heads": 1,
        "max_position_embeddings": CONTEXT, "vocab_size": 7, "rms_norm_eps": 1e-5,
        "hidden_act": "silu", "rope_theta": 10000., "tie_word_embeddings": false,
        "torch_dtype": "float32"
    })
}

fn qwen_config(qwen3: bool, qwen3_bias: bool) -> Value {
    let mut config = config();
    config["rope_theta"] = json!(1_000_000.);
    config["use_sliding_window"] = json!(false);
    config["max_window_layers"] = json!(LAYERS);
    if qwen3 {
        config["model_type"] = json!("qwen3");
        config["architectures"] = json!(["Qwen3ForCausalLM"]);
        config["head_dim"] = json!(HEAD);
        config["num_attention_heads"] = json!(3);
        config["attention_bias"] = json!(qwen3_bias);
        config["sliding_window"] = Value::Null;
        config["layer_types"] = json!(["full_attention", "full_attention"]);
    } else {
        config["model_type"] = json!("qwen2");
        config["architectures"] = json!(["Qwen2ForCausalLM"]);
        config["sliding_window"] = json!(CONTEXT);
    }
    config
}

fn mixtral_config() -> Value {
    let mut config = config();
    config["model_type"] = json!("mixtral");
    config["architectures"] = json!(["MixtralForCausalLM"]);
    config["num_local_experts"] = json!(3);
    config["num_experts_per_tok"] = json!(2);
    config
}

fn fixture() -> oracle::Fixture {
    let mut fixture = oracle::Fixture::new(HIDDEN, vec![HEAD; LAYERS]);
    for (name, _, _, bytes) in &mut fixture.wire {
        if name.contains("norm") {
            let values = fixture.weights.get_mut(name).unwrap();
            for (i, value) in values.iter_mut().enumerate() {
                *value = 0.85 + i as f32 * 0.04;
            }
            *bytes = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        }
    }
    fixture
}

#[derive(Clone)]
struct SourceTensor {
    name: String,
    shape: Vec<usize>,
    bytes: Vec<u8>,
    dtype: &'static str,
}

fn fuse_source_projections(
    tensors: &mut Vec<SourceTensor>,
    layer: usize,
    roles: &[&str],
    target: &str,
) {
    let path = |role: &str| format!("model.layers.{layer}.{role}.weight");
    let mut constituents = roles.iter().map(|role| {
        let name = path(role);
        let index = tensors.iter().position(|t| t.name == name).unwrap();
        tensors.swap_remove(index)
    });
    let mut fused = constituents.next().unwrap();
    for tensor in constituents {
        assert_eq!(tensor.shape[1], fused.shape[1]);
        assert_eq!(tensor.dtype, fused.dtype);
        fused.shape[0] += tensor.shape[0];
        fused.bytes.extend(tensor.bytes);
    }
    fused.name = path(target);
    tensors.push(fused);
}

fn hf_key(gguf: &str) -> String {
    match gguf {
        "token_embd.weight" => EMBEDDING.into(),
        "output.weight" => HEAD_KEY.into(),
        "output.bias" => "lm_head.bias".into(),
        "output_norm.weight" => "model.norm.weight".into(),
        "output_norm.bias" => "model.norm.bias".into(),
        name => {
            let fields: Vec<_> = name.split('.').collect();
            if let Some(role) = match fields[2] {
                "ffn_gate_up_exps" => Some("mlp.experts.gate_up_proj"),
                "ffn_down_exps" => Some("mlp.experts.down_proj"),
                _ => None,
            } {
                return format!("model.layers.{}.{role}", fields[1]);
            }
            let role = match fields[2] {
                "attn_norm" => "input_layernorm",
                "attn_q" => "self_attn.q_proj",
                "attn_k" => "self_attn.k_proj",
                "attn_v" => "self_attn.v_proj",
                "attn_output" => "self_attn.o_proj",
                "attn_q_norm" => "self_attn.q_norm",
                "attn_k_norm" => "self_attn.k_norm",
                "post_attention_norm" => "post_attention_layernorm",
                "post_ffw_norm" => "post_feedforward_layernorm",
                "ffn_norm" => "post_attention_layernorm",
                "ffn_gate" => "mlp.gate_proj",
                "ffn_up" => "mlp.up_proj",
                "ffn_down" => "mlp.down_proj",
                "ffn_gate_inp" => "mlp.gate",
                "ffn_gate_shexp" => "mlp.shared_expert.gate_proj",
                "ffn_up_shexp" => "mlp.shared_expert.up_proj",
                "ffn_down_shexp" => "mlp.shared_expert.down_proj",
                "ffn_gate_inp_shexp" => "mlp.shared_expert_gate",
                other => panic!("unexpected fixture role {other}"),
            };
            format!("model.layers.{}.{role}.{}", fields[1], fields[3])
        }
    }
}

// Per head, GGUF interleaves real/imaginary rows; Transformers stores them in halves.
// The fixture writes native source rows, not a conversion performed by either importer.
fn hf_tensors(fixture: &oracle::Fixture, permute: bool, dtype: &'static str) -> Vec<SourceTensor> {
    hf_tensors_with_keys(fixture, permute, dtype, hf_key)
}

fn hf_tensors_with_keys(
    fixture: &oracle::Fixture,
    permute: bool,
    dtype: &'static str,
    key_map: impl Fn(&str) -> String,
) -> Vec<SourceTensor> {
    fixture
        .wire
        .iter()
        .map(|(key, _, shape, _)| {
            let values = &fixture.weights[key];
            let values =
                if permute && (key.ends_with("attn_q.weight") || key.ends_with("attn_k.weight")) {
                    values
                        .chunks_exact(HEAD * HIDDEN)
                        .flat_map(|head| {
                            (0..HEAD)
                                .step_by(2)
                                .chain((1..HEAD).step_by(2))
                                .flat_map(move |row| {
                                    head[row * HIDDEN..(row + 1) * HIDDEN].iter().copied()
                                })
                        })
                        .collect()
                } else {
                    values.clone()
                };
            let bytes = match dtype {
                "F32" => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
                "F16" => values
                    .iter()
                    .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                    .collect(),
                "BF16" => values
                    .iter()
                    .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
                    .collect(),
                other => panic!("unexpected fixture dtype {other}"),
            };
            SourceTensor {
                name: key_map(key),
                shape: shape.iter().map(|&x| x as usize).collect(),
                bytes,
                dtype,
            }
        })
        .collect()
}

fn write_shard(path: &Path, tensors: &[&SourceTensor]) -> BTreeMap<String, usize> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offsets = BTreeMap::new();
    for tensor in tensors {
        let start = payload.len();
        payload.extend_from_slice(&tensor.bytes);
        assert!(offsets.insert(tensor.name.clone(), start).is_none());
        header.insert(
            tensor.name.clone(),
            json!({
                "dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": [start, payload.len()]
            }),
        );
    }
    let mut json = serde_json::to_vec(&header).unwrap();
    json.resize(json.len().next_multiple_of(8), b' ');
    let end = 8 + json.len();
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json);
    file.extend(payload);
    fs::write(path, file).unwrap();
    for offset in offsets.values_mut() {
        *offset += end;
    }
    offsets
}

fn write_config(root: &Path, config: &Value) {
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(config).unwrap(),
    )
    .unwrap();
}

fn write_checkpoint(
    root: &Path,
    config: &Value,
    tensors: &[SourceTensor],
    sharded: bool,
) -> BTreeMap<String, (PathBuf, usize)> {
    write_config(root, config);
    let mut windows = BTreeMap::new();
    let mut weight_map = BTreeMap::new();
    let shards: &[&str] = if sharded {
        &[SHARD_A, SHARD_B]
    } else {
        &[SINGLE]
    };
    for (i, &shard) in shards.iter().enumerate() {
        let here: Vec<_> = tensors.iter().skip(i).step_by(shards.len()).collect();
        let path = root.join(shard);
        for (key, offset) in write_shard(&path, &here) {
            weight_map.insert(key.clone(), shard);
            windows.insert(key, (path.canonicalize().unwrap(), offset));
        }
    }
    if sharded {
        fs::write(
            root.join(INDEX),
            serde_json::to_vec(&json!({"weight_map":weight_map})).unwrap(),
        )
        .unwrap();
    }
    windows
}

fn import(root: &Path, admission: Arc<Admission>) -> ImportedCheckpoint {
    import_checkpoint(root, admission, ImportOptions::default()).unwrap_or_else(|e| panic!("{e:#}"))
}

fn reject(root: &Path, required: &str) {
    let admission = Arc::new(Admission::default());
    let error = match import_checkpoint(root, admission.clone(), ImportOptions::default()) {
        Ok(_) => panic!("unexpected successful import; expected {required:?}"),
        Err(error) => format!("{error:#}"),
    };
    assert!(
        error.contains(required),
        "expected {required:?}, got {error}"
    );
    assert_eq!(admission.live.load(Ordering::SeqCst), 0);
}

fn assert_original(
    imported: &ImportedCheckpoint,
    expected: &[SourceTensor],
    windows: &BTreeMap<String, (PathBuf, usize)>,
    admission: &Admission,
    shards: usize,
    tied: bool,
) {
    assert_windows(
        &imported.weights,
        expected,
        windows,
        admission,
        shards,
        tied,
    );
}

fn assert_windows(
    weights: &WeightStore,
    expected: &[SourceTensor],
    windows: &BTreeMap<String, (PathBuf, usize)>,
    admission: &Admission,
    shards: usize,
    tied: bool,
) {
    let mut maps = BTreeMap::<_, usize>::new();
    for tensor in expected {
        let bound = weights.named_initializer(&tensor.name);
        if tied && tensor.name == HEAD_KEY {
            assert!(
                bound.is_none(),
                "a tied head must share the original embedding initializer"
            );
            continue;
        }
        let bound = bound.unwrap_or_else(|| panic!("missing {}", tensor.name));
        let weight = bound.weight();
        assert_eq!(weight.dims(), tensor.shape);
        assert_eq!(
            weight.dtype(),
            match tensor.dtype {
                "F32" => DataType::Float32,
                "F16" => DataType::Float16,
                "BF16" => DataType::BFloat16,
                other => panic!("unexpected fixture dtype {other}"),
            }
        );
        assert_eq!(weights.bytes(weight).unwrap(), tensor.bytes);
        let (id, offset, length) = weights.external_mmap_provenance(weight).unwrap();
        let (expected_path, expected_offset) = &windows[&tensor.name];
        assert!(matches!(weight, WeightRef::External { path, .. } if path == expected_path));
        assert_eq!((offset, length), (*expected_offset, tensor.bytes.len()));
        assert_eq!(*maps.entry(expected_path).or_insert(id), id);
    }
    assert_eq!(maps.values().collect::<BTreeSet<_>>().len(), shards);
    assert_eq!(admission.calls.load(Ordering::SeqCst), shards);
    assert_eq!(admission.live.load(Ordering::SeqCst), shards);
}

fn session(graph: Graph, weights: Arc<WeightStore>, optimization: &str) -> InferenceSession {
    InferenceSession::builder()
        .model_graph(quality::checked(graph), weights)
        .execution_provider(crate::cpu_for_test(optimization))
        .build()
        .unwrap()
}

fn near(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= ATOL + RTOL * e.abs(),
            "{label}[{i}] Native={a} reference={e}"
        );
    }
}

// Compare HF split-half RoPE keys in the scalar oracle's adjacent basis.
fn adjacent_keys(values: &mut [f32]) {
    for head in values.chunks_exact_mut(HEAD) {
        let adjacent = [head[0], head[3], head[1], head[4], head[2], head[5]];
        head.copy_from_slice(&adjacent);
    }
}

fn check_trace(
    graph: Graph,
    weights: Arc<WeightStore>,
    optimization: &str,
    fixture: &oracle::Fixture,
    hf_basis: bool,
) -> Vec<BTreeMap<String, Vec<f32>>> {
    let mut session = session(graph, weights, optimization);
    let ids = [1, 3, 2, 5, 4];
    let position_ids = [0, 2, 5, 8, 11];
    let mut before = 0;
    let mut cache = BTreeMap::new();
    let layers = fixture.head_dims.len();
    for layer in 0..layers {
        for role in ["key", "value"] {
            cache.insert(
                format!("past_key_values.{layer}.{role}"),
                Tensor::zeros(
                    DataType::Float32,
                    vec![1, fixture.kv_heads, 0, fixture.head_dims[layer]],
                )
                .unwrap(),
            );
        }
    }
    let mut trace = Vec::new();
    for after in [3, 4, 5] {
        let count = after - before;
        let input = Tensor::from_i64(&[1, count], &ids[before..after]).unwrap();
        let positions = Tensor::from_i64(&[1, count], &position_ids[before..after]).unwrap();
        let mut inputs = vec![("input_ids", &input), ("position_ids", &positions)];
        inputs.extend(cache.iter().map(|(name, tensor)| (name.as_str(), tensor)));
        let output_names: Vec<_> = session.outputs().iter().map(|p| p.name.clone()).collect();
        let outputs = session.run(&inputs).unwrap();
        let reference = fixture.reference_positions(
            &ids[..after]
                .iter()
                .map(|&id| id as usize)
                .collect::<Vec<_>>(),
            &position_ids[..after],
            1.,
            DataType::Float32.to_onnx(),
        );
        let mut compared = BTreeMap::new();
        cache.clear();
        assert_eq!(outputs.len(), 2 + 2 * layers);
        for (name, out) in output_names.into_iter().zip(outputs) {
            assert_eq!(out.dtype, DataType::Float32, "{name}");
            let mut values = out.to_vec_f32();
            let expected = &reference[&name];
            if name.starts_with("present.") {
                let layer: usize = name.split('.').nth(1).unwrap().parse().unwrap();
                let width = fixture.head_dims[layer];
                assert_eq!(out.shape, [1, fixture.kv_heads, after, width], "{name}");
                // Feed back the unmodified cache. Only normalize the compared K basis.
                cache.insert(name.replacen("present.", "past_key_values.", 1), out);
                if hf_basis && name.ends_with(".key") {
                    adjacent_keys(&mut values);
                }
                near(&values, expected, &name);
            } else {
                let width = if name == "logits" {
                    fixture.vocab
                } else {
                    fixture.hidden
                };
                assert_eq!(out.shape, [1, count, width], "{name}");
                near(&values, &expected[before * width..], &name);
            }
            compared.insert(name, values);
        }
        trace.push(compared);
        before = after;
    }
    trace
}

fn paired_gguf_options() -> BuildOptions {
    BuildOptions {
        sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
        context_limit: None,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 2000,
        max_inline_bytes: 65536,
    }
}

#[path = "support/paired_import_probe.rs"]
mod paired_import_probe;

#[test]
fn paired_llama_matches_scalar_prefill_decode_and_both_cache_roles() {
    let fixture = fixture();
    let hf = tempfile::tempdir().unwrap();
    let tensors = hf_tensors(&fixture, true, "F32");
    let unpermuted = hf_tensors(&fixture, false, "F32");
    for key in [Q, K, V] {
        let tensor = tensors.iter().find(|t| t.name == key).unwrap();
        let original = unpermuted.iter().find(|t| t.name == key).unwrap();
        let row_bytes = HIDDEN * 4;
        for (actual, source) in tensor
            .bytes
            .chunks_exact(HEAD * row_bytes)
            .zip(original.bytes.chunks_exact(HEAD * row_bytes))
        {
            let row = |r: usize| &source[r * row_bytes..(r + 1) * row_bytes];
            if key == V {
                assert_eq!(actual, source);
            } else {
                assert_ne!(row(1), row(2));
                assert_eq!(
                    actual,
                    [row(0), row(2), row(4), row(1), row(3), row(5)].concat()
                );
            }
        }
    }
    let mut wrong_layout = fixture.clone();
    wrong_layout.rotary_split_half = true;
    let expected = fixture.reference(&[1, 3, 2, 5], 1., 1);
    let wrong = wrong_layout.reference(&[1, 3, 2, 5], 1., 1);
    assert!(
        wrong["logits"]
            .iter()
            .zip(&expected["logits"])
            .any(|(a, b)| (a - b).abs() > 0.005),
        "the fixture must detect using identical Q/K rows with different rotary pairing"
    );

    let windows = write_checkpoint(hf.path(), &config(), &tensors, true);
    let admission = Arc::new(Admission::default());
    let imported = import(hf.path(), admission.clone());
    assert_original(&imported, &tensors, &windows, &admission, 2, false);

    let gguf = tempfile::tempdir().unwrap();
    let member = "fixture.gguf";
    fs::write(gguf.path().join(member), oracle::gguf(&fixture)).unwrap();
    let gguf_admission = Arc::new(Admission::default());
    let source = OpenedWeightSource::open_confined(gguf.path(), member, member)
        .unwrap()
        .admit_and_map(gguf_admission.clone(), || Ok(()))
        .unwrap();
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let gguf_model = onnx_gguf_importer::build(&group, paired_gguf_options()).unwrap();
    let hf_info = imported.model.graph_info().unwrap();
    let gguf_info = gguf_model.graph_info().unwrap();
    let hf_abi = imported.model.decoder_abi();
    let gguf_abi = gguf_model.decoder_abi();
    assert_eq!(hf_abi, gguf_abi);
    assert_eq!(hf_info.inputs, gguf_info.inputs);
    assert_eq!(hf_info.outputs, gguf_info.outputs);
    assert_eq!(
        hf_info
            .inputs
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        [
            "input_ids",
            "position_ids",
            "past_key_values.0.key",
            "past_key_values.0.value",
            "past_key_values.1.key",
            "past_key_values.1.value",
        ]
    );
    assert_eq!(
        hf_info
            .outputs
            .iter()
            .map(|p| p.name.as_str())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "logits",
            "last_hidden_state",
            "present.0.key",
            "present.0.value",
            "present.1.key",
            "present.1.value"
        ])
    );
    for (graph, interleaved) in [(&imported.model.graph, 0), (&gguf_model.graph, 1)] {
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        assert!(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| node.op_type == "Gemm")
                .count()
                > 7 * LAYERS
        );
        assert!(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| node.op_type == "Gemm")
                .all(|(_, node)| {
                    matches!(node.attributes.get("transB"), Some(Attribute::Int(1)))
                })
        );
        let rotations: Vec<_> = graph
            .nodes()
            .iter()
            .filter(|(_, node)| node.op_type == "RotaryEmbedding")
            .map(|(_, node)| node.attr("interleaved").and_then(Attribute::as_int))
            .collect();
        assert_eq!(rotations, vec![Some(interleaved); 2 * LAYERS]);
    }
    let (gguf_graph, gguf_weights) = nxrt_loader::bind_graph_keyed_weights(
        gguf_model.graph,
        &[KeyedWeightFile::gguf_source(source.clone())],
        Some(gguf_admission.clone()),
        &Default::default(),
    )
    .unwrap();
    for (key, _, _, bytes) in &fixture.wire {
        let bound = gguf_weights.named_initializer(key).unwrap();
        assert_eq!(gguf_weights.bytes(bound.weight()).unwrap(), bytes);
        assert_eq!(
            gguf_weights
                .external_mmap_provenance(bound.weight())
                .unwrap()
                .0,
            source.mapping().identity()
        );
    }
    assert_eq!(gguf_admission.calls.load(Ordering::SeqCst), 1);

    let facts = MetadataBuilder::new()
        .model(ModelCapabilities {
            max_sequence_length: Some(CONTEXT),
            vocab_size: Some(fixture.vocab),
            ..Default::default()
        })
        .build()
        .unwrap();
    // The synthetic checkpoint pair has no tokenizer artifacts.
    let tokens = TokenFacts {
        eos_token_id: vec![6],
        ..Default::default()
    };
    let assemble = |graph, weights, abi| {
        let component = ComponentArtifact::from_graph(graph);
        let metadata = declare_decoder_metadata(
            abi,
            0,
            &component.graph_info().unwrap(),
            ComponentImplementation::Graph,
            facts.clone(),
            &tokens,
        )
        .unwrap();
        ModelAssembly::new(DECODER_COMPONENT, component, weights)
            .metadata(metadata)
            .unwrap()
            .finish()
            .unwrap()
    };
    let hf_artifact = assemble(imported.model.graph, imported.weights, hf_abi);
    let gguf_artifact = assemble(gguf_graph, gguf_weights, gguf_abi);
    let metadata = hf_artifact
        .metadata()
        .expect("finalized Transformers metadata");
    let gguf_metadata = gguf_artifact.metadata().expect("finalized GGUF metadata");
    assert_eq!(
        serde_json::to_value(metadata).unwrap(),
        serde_json::to_value(gguf_metadata).unwrap(),
    );
    let decoder = metadata.decoder_io().expect("finalized decoder workflow");
    assert_eq!(decoder.token_input.as_deref(), Some("input_ids"));
    assert_eq!(decoder.logits_output.as_deref(), Some("logits"));
    let [cache] = decoder.state_groups.as_slice() else {
        panic!("expected exactly one decoder KV group");
    };
    assert_eq!(cache.update, Some(StateUpdate::Append));
    assert_eq!(cache.ports.len(), 2 * LAYERS);
    for layer in 0..LAYERS {
        for role in [StatePortRole::Key, StatePortRole::Value] {
            let port = cache
                .ports
                .iter()
                .find(|port| port.layer == Some(layer) && port.role == Some(role))
                .unwrap_or_else(|| panic!("missing layer {layer} {role:?} cache port"));
            assert!(matches!(
                port.recurrence,
                ShapeRecurrence::Bounded { axis: 2, .. }
            ));
            assert_eq!(port.maximum_extent, Some(CONTEXT));
            let seed = port.initializer.as_ref().expect("empty cache seed");
            assert_eq!(seed.contract.shape[2], TensorDimension::Fixed(0));
        }
    }

    let hf = hf_artifact.single().unwrap();
    let gguf = gguf_artifact.single().unwrap();
    for optimization in ["none", "all"] {
        let hf_trace = check_trace(
            hf.component().graph().clone(),
            hf.weights().clone(),
            optimization,
            &fixture,
            true,
        );
        let gguf_trace = check_trace(
            gguf.component().graph().clone(),
            gguf.weights().clone(),
            optimization,
            &fixture,
            false,
        );
        for (hf, gguf) in hf_trace.iter().zip(&gguf_trace) {
            for (name, expected) in gguf {
                near(&hf[name], expected, name);
            }
        }
    }
}

fn round_weights(fixture: &mut oracle::Fixture, dtype: &str) {
    for weight in fixture.weights.values_mut().flatten() {
        *weight = if dtype == "F16" {
            half::f16::from_f32(*weight).to_f32()
        } else {
            half::bf16::from_f32(*weight).to_f32()
        };
    }
}

#[test]
fn single_file_ties_keep_one_initializer_and_narrow_storage() {
    for (dtype, name, explicit) in [("F16", "float16", false), ("BF16", "bfloat16", true)] {
        let root = tempfile::tempdir().unwrap();
        let mut config = config();
        config["tie_word_embeddings"] = json!(true);
        config.as_object_mut().unwrap().remove("torch_dtype");
        config["dtype"] = json!(name);
        config.as_object_mut().unwrap().remove("rope_theta");
        config["rope_parameters"] = json!({"rope_type":"default", "rope_theta":10000.});
        let mut fixture = fixture();
        fixture.weights.remove("output.weight");
        fixture.wire.retain(|(key, ..)| key != "output.weight");
        round_weights(&mut fixture, dtype);
        let mut tensors = hf_tensors(&fixture, true, dtype);
        if explicit {
            let mut copy = tensors
                .iter()
                .find(|t| t.name == EMBEDDING)
                .unwrap()
                .clone();
            copy.name = HEAD_KEY.into();
            tensors.push(copy);
        }
        let windows = write_checkpoint(root.path(), &config, &tensors, false);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(&imported, &tensors, &windows, &admission, 1, true);
        assert!(
            imported
                .model
                .graph
                .nodes()
                .iter()
                .any(|(_, node)| node.op_type == "Cast")
        );
        check_trace(
            imported.model.graph,
            imported.weights,
            "none",
            &fixture,
            true,
        );
        assert_eq!(admission.live.load(Ordering::SeqCst), 0);
    }
}

fn check_qwen(qwen3: bool, qwen3_bias: bool) {
    let root = tempfile::tempdir().unwrap();
    let mut fixture = oracle::qwen(qwen3, qwen3_bias);
    let mut config = qwen_config(qwen3, qwen3_bias);
    let dtype = if qwen3_bias {
        "F32"
    } else {
        for value in fixture.weights.values_mut().flatten() {
            *value = half::bf16::from_f32(*value).to_f32();
        }
        config["torch_dtype"] = json!("bfloat16");
        "BF16"
    };
    let tensors = hf_tensors(&fixture, false, dtype);
    let windows = write_checkpoint(root.path(), &config, &tensors, !qwen3);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(
        &imported,
        &tensors,
        &windows,
        &admission,
        if qwen3 { 1 } else { 2 },
        false,
    );
    let graph = imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(
        graph
            .nodes()
            .iter()
            .all(|(_, node)| node.is_default_domain())
    );
    assert_eq!(
        graph
            .nodes()
            .iter()
            .filter(|(_, node)| node.op_type == "Gemm"
                && node.attr("transB").and_then(Attribute::as_int) == Some(1))
            .count(),
        7 * LAYERS + 1,
    );
    for optimization in ["none", "all"] {
        check_trace(
            graph.clone(),
            imported.weights.clone(),
            optimization,
            &fixture,
            false,
        );
    }
}

#[test]
fn tiny_jev_reuses_qwen_hidden_rows_without_a_language_head() {
    let root = tempfile::tempdir().unwrap();
    let fixture = oracle::qwen(true, false);
    let mut config = qwen_config(true, false);
    config["model_type"] = json!("tiny_jev");
    config["architectures"] = json!(["TinyJevModel"]);
    config["tie_word_embeddings"] = json!(true);
    config["cue"] = json!(" - correct?");
    config["opt_token"] = json!("<opt>");
    config["temperature"] = json!(0.75);
    let mut tensors = hf_tensors(&fixture, false, "F32");
    tensors.retain(|t| t.name != HEAD_KEY);
    let mut row = vec![0f32; HIDDEN];
    row[0] = 1.;
    for (name, shape, values) in [
        ("head.weight", vec![1, HIDDEN], row),
        ("head.bias", vec![1], vec![0.25]),
    ] {
        tensors.push(SourceTensor {
            name: name.into(),
            shape,
            bytes: values.into_iter().flat_map(f32::to_le_bytes).collect(),
            dtype: "F32",
        });
    }
    write_checkpoint(root.path(), &config, &tensors, false);
    let import = || {
        onnx_transformers_importer::import_tiny_jev_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
    };
    let model = import().unwrap();
    assert_eq!(
        model
            .graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type == "Gemm")
            .count(),
        7 * LAYERS + 1
    );
    let ids = Tensor::from_i64(&[1, 3], &[1, 3, 2]).unwrap();
    let reference =
        fixture.reference_positions(&[1, 3, 2], &[0, 1, 2], 1., DataType::Float32.to_onnx());
    let scores: Vec<_> = reference["last_hidden_state"]
        .chunks_exact(HIDDEN)
        .map(|h| {
            let mean = h.iter().sum::<f32>() / HIDDEN as f32;
            let var = h.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / HIDDEN as f32;
            ((h[0] - mean) / (var + 1e-5).sqrt() + 0.25) / 0.75
        })
        .collect();
    for mode in ["none", "all"] {
        let mut session = session(model.graph.clone(), model.weights.clone(), mode);
        for order in [vec![2, 0], vec![1, 2, 0]] {
            let positions = Tensor::from_i64(&[1, order.len()], &order).unwrap();
            let mask =
                Tensor::from_raw(DataType::Bool, vec![1, order.len()], &vec![1; order.len()])
                    .unwrap();
            let result = session
                .run(&[
                    ("input_ids", &ids),
                    ("opt_positions", &positions),
                    ("opt_mask", &mask),
                ])
                .unwrap();
            let expected: Vec<_> = order.iter().map(|&i| scores[i as usize]).collect();
            near(&result[0].to_vec_f32(), &expected, "Tiny-Jev cue scores");
        }
    }
    config["cue"] = json!("");
    fs::write(
        root.path().join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let err = import().err().expect("reject an empty cue");
    assert!(format!("{err:#}").contains("nonempty cue"));
}

#[test]
fn qwen2_preserves_separate_query_key_value_biases() {
    check_qwen(false, false);
}

#[test]
fn audioflamingo3_replaces_placeholders_and_replays_nested_qwen2_cache() {
    check_media_placeholder_decoder(PlaceholderDecoder::AudioFlamingo);
}

#[test]
fn moss_replaces_placeholders_and_replays_tied_qwen3_cache() {
    check_media_placeholder_decoder(PlaceholderDecoder::Moss);
}

#[test]
fn qianfan_replays_untied_qwen3_with_stale_language_shard_index() {
    check_media_placeholder_decoder(PlaceholderDecoder::Qianfan);
}

#[test]
fn voxtral_replays_nested_llama_with_audio_placeholders() {
    check_media_placeholder_decoder(PlaceholderDecoder::Voxtral);
}

#[test]
fn voxtral_realtime_stem_replays_both_convolution_histories() {
    use onnx_transformers_importer::import_voxtral_realtime_stem_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"voxtral_realtime", "dtype":"bfloat16",
        "audio_config":{"model_type":"voxtral_realtime_encoder","hidden_size":1,"num_mel_bins":1},
        "text_config":{"model_type":"voxtral_realtime_text","hidden_size":2},
    });
    let enc = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let tensors: Vec<_> = [
        ("conv1.weight", vec![1, 1, 3], vec![0.5, 0.25, 1.]),
        ("conv1.bias", vec![1], vec![0.125]),
        ("conv2.weight", vec![1, 1, 3], vec![-0.5, 1., 0.25]),
        ("conv2.bias", vec![1], vec![0.25]),
    ]
    .into_iter()
    .map(|(key, shape, x)| SourceTensor {
        name: format!("audio_tower.embedder.{key}"),
        shape,
        dtype: "BF16",
        bytes: enc(&x),
    })
    .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (artifact, weights) = import_voxtral_realtime_stem_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let (graph, groups) = artifact.into_parts();
    assert_eq!(groups.len(), 2);
    assert!(groups.iter().all(|g| g.ports.len() == 1));
    let mut m = session(graph, weights, "none");
    let mut h1 = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2]).unwrap();
    let mut h2 = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 1]).unwrap();
    let samples = [0.5f32, 1., -2., 3., 0.25, -0.5];
    let input = |rows: &[f32]| {
        Tensor::from_raw(
            DataType::BFloat16,
            vec![1, 1, rows.len() / 2, 2],
            &enc(rows),
        )
        .unwrap()
    };
    let mut run = |x: &Tensor, h1: &Tensor, h2: &Tensor| {
        m.run(&[
            ("input_features", x),
            ("past_state.0.convolution", h1),
            ("past_state.1.convolution", h2),
        ])
        .unwrap()
    };
    let all = run(&input(&samples), &h1, &h2);
    assert_eq!(all[0].shape, [1, 3, 1]);
    assert_eq!(all[1].to_vec_f32(), samples[4..]);
    let mut chunked = Vec::new();
    for rows in [&samples[..2], &samples[2..]] {
        let out = run(&input(rows), &h1, &h2);
        chunked.extend_from_slice(out[0].as_bytes());
        h1 = out[1].clone();
        h2 = out[2].clone();
    }
    assert_eq!(chunked, all[0].as_bytes());
    assert_eq!(h1.as_bytes(), all[1].as_bytes());
    assert_eq!(h2.as_bytes(), all[2].as_bytes());
    assert_ne!(h2.to_vec_f32(), [0.]);
}

fn voxtral_realtime_encoder_fixture() -> (Value, Vec<SourceTensor>) {
    let cfg = json!({
        "model_type":"voxtral_realtime", "dtype":"bfloat16", "downsample_factor":2,
        "audio_config":{"model_type":"voxtral_realtime_encoder","hidden_size":3,"num_mel_bins":1,
            "intermediate_size":4,"num_hidden_layers":1,"num_attention_heads":2,
            "num_key_value_heads":1,"head_dim":2,"sliding_window":3,
            "rope_parameters":{"rope_type":"default","rope_theta":1000000.0}},
        "text_config":{"model_type":"voxtral_realtime_text","hidden_size":3},
    });
    let tensors = [
        ("norm.weight", vec![3]),
        ("layers.0.self_attn_layer_norm.weight", vec![3]),
        ("layers.0.self_attn.q_proj.weight", vec![4, 3]),
        ("layers.0.self_attn.q_proj.bias", vec![4]),
        ("layers.0.self_attn.k_proj.weight", vec![2, 3]),
        ("layers.0.self_attn.v_proj.weight", vec![2, 3]),
        ("layers.0.self_attn.v_proj.bias", vec![2]),
        ("layers.0.self_attn.o_proj.weight", vec![3, 4]),
        ("layers.0.self_attn.o_proj.bias", vec![3]),
        ("layers.0.final_layer_norm.weight", vec![3]),
        ("layers.0.mlp.gate_proj.weight", vec![4, 3]),
        ("layers.0.mlp.up_proj.weight", vec![4, 3]),
        ("layers.0.mlp.down_proj.weight", vec![3, 4]),
        ("layers.0.mlp.down_proj.bias", vec![3]),
    ]
    .into_iter()
    .enumerate()
    .map(|(p, (key, shape))| {
        let data = (0..shape.iter().product::<usize>())
            .map(|i| ((3 * p + 5 * i + i / 3) % 17) as f32 / 16. - 0.5)
            .collect::<Vec<_>>();
        SourceTensor {
            name: format!("audio_tower.{key}"),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&data),
        }
    })
    .collect();
    (cfg, tensors)
}

fn voxtral_bf16_bytes(x: &[f32]) -> Vec<u8> {
    x.iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect()
}

#[test]
fn voxtral_realtime_encoder_replays_beyond_the_sliding_window() {
    use onnx_transformers_importer::import_voxtral_realtime_encoder_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let (cfg, tensors) = voxtral_realtime_encoder_fixture();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let (artifact, weights) = import_voxtral_realtime_encoder_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    for t in tensors {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let (graph, groups) = artifact.into_parts();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].update, Some(StateUpdate::Replace));
    let mut model = session(graph, weights, "none");
    let samples = [
        1., 2., 3., 4., -5., 6., -0.5, 0.75, 0.25, 1.5, -3., 2., 2., 3., 4., 1., 1., -2., 2., 4.,
        3.,
    ];
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap();
    let mut run = |start, n: usize, samples: &[f32], key: &Tensor, value: &Tensor| {
        let input = Tensor::from_raw(
            DataType::BFloat16,
            vec![1, n, 3],
            &voxtral_bf16_bytes(&samples[3 * start..3 * (start + n)]),
        )
        .unwrap();
        let ids = (start..start + n)
            .flat_map(|i| (i as i64).to_le_bytes())
            .collect::<Vec<_>>();
        let ids = Tensor::from_raw(DataType::Int64, vec![1, n], &ids).unwrap();
        model
            .run(&[
                ("inputs_embeds", &input),
                ("position_ids", &ids),
                ("past_state.0.key", key),
                ("past_state.0.value", value),
            ])
            .unwrap()
    };
    let all = run(0, 7, &samples, &empty, &empty);
    assert_eq!(all[0].shape, [1, 7, 3]);
    assert_eq!(all[1].shape, [1, 1, 2, 2]);
    assert_eq!(all[2].shape, [1, 1, 2, 2]);
    // Independent eager reference with BF16 rounding at each source operation.
    let expected = [
        -0.16309, -0.20801, 0.16113, -0.38477, 0.17480, 0.15430, 0.43750, -0.27734, 0.02893,
        -0.31445, 0.23730, 0.12500, -0.26953, -0.20508, 0.15332, -0.23730, -0.18555, -0.16797,
        -0.26367, -0.26172, 0.11182,
    ];
    let actual = all[0]
        .as_bytes()
        .chunks_exact(2)
        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32());
    for (i, (actual, expected)) in actual.zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 0.004,
            "encoder output {i}: {actual} vs {expected}"
        );
    }
    let mut out = Vec::new();
    let mut state = [empty.clone(), empty.clone()];
    for (start, n) in [(0, 1), (1, 4), (5, 2)] {
        let chunk = run(start, n, &samples, &state[0], &state[1]);
        out.extend_from_slice(chunk[0].as_bytes());
        state = [chunk[1].clone(), chunk[2].clone()];
    }
    assert_eq!(out, all[0].as_bytes());
    assert_eq!(state[0].as_bytes(), all[1].as_bytes());
    assert_eq!(state[1].as_bytes(), all[2].as_bytes());
    let mut changed = samples;
    changed[..3].copy_from_slice(&[-1., 0.125, 4.]);
    let changed = run(0, 7, &changed, &empty, &empty);
    assert_ne!(&changed[0].as_bytes()[..6], &out[..6]);
    assert_eq!(&changed[0].as_bytes()[18..], &out[18..]);
}

#[test]
fn voxtral_realtime_waveform_conditions_generation_and_replays_audio_and_text_state() {
    use nxrt_preprocess::audio::{
        AnalysisFrameCount, AnalysisWindow, CenterPadding, LogMelConfig, LogMelExtractor,
        MelLogarithm, SpectrumProjection, WindowFunction, WindowSampling, roundtrip_pcm16_floor,
    };
    use onnx_transformers_importer::{
        import_voxtral_realtime_audio_checkpoint, import_voxtral_realtime_encoder_checkpoint,
        import_voxtral_realtime_input_profile, import_voxtral_realtime_projector_checkpoint,
        import_voxtral_realtime_stem_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let (mut cfg, mut tensors) = voxtral_realtime_encoder_fixture();
    let (text, text_tensors) = voxtral_realtime_text::text_fixture();
    cfg["text_config"] = text;
    for (name, shape) in [
        ("audio_tower.embedder.conv1.weight", vec![3, 1, 3]),
        ("audio_tower.embedder.conv1.bias", vec![3]),
        ("audio_tower.embedder.conv2.weight", vec![3, 3, 3]),
        ("audio_tower.embedder.conv2.bias", vec![3]),
        ("multi_modal_projector.linear_1.weight", vec![4, 6]),
        ("multi_modal_projector.linear_2.weight", vec![4, 4]),
    ] {
        let data = (0..shape.iter().product::<usize>())
            .map(|i| (i * 3 % 13) as f32 / 16. - 0.375)
            .collect::<Vec<_>>();
        tensors.push(SourceTensor {
            name: name.into(),
            shape,
            dtype: "BF16",
            bytes: voxtral_bf16_bytes(&data),
        });
    }
    let audio_tensors = tensors.len();
    tensors.extend(text_tensors);
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let processor = json!({
        "processor_class": "VoxtralRealtimeProcessor",
        "feature_extractor": {
            "feature_extractor_type": "VoxtralRealtimeFeatureExtractor",
            "feature_size": 1, "sampling_rate": 16000, "hop_length": 16,
            "n_fft": 40, "win_length": 40, "padding_value": 0,
            "padding_side": "right", "global_log_mel_max": 1.5
        }
    });
    let processor_path = root.path().join("processor_config.json");
    std::fs::write(&processor_path, processor.to_string()).unwrap();
    std::fs::write(
        root.path().join("tekken.json"),
        json!({
            "audio": {
                "sampling_rate": 16000, "frame_rate": 250,
                "audio_encoding_config": {"num_mel_bins": 1, "hop_length": 16, "window_size": 40},
                "transcription_delay_ms": 8,
                "streaming_n_left_pad_tokens": 1, "transcription_format": "streaming"
            },
            "special_tokens": [
                {"rank": 1, "token_str": "<s>", "is_control": true},
                {"rank": 2, "token_str": "[STREAMING_PAD]", "is_control": true}
            ]
        })
        .to_string(),
    )
    .unwrap();
    let profile = import_voxtral_realtime_input_profile(root.path()).unwrap();
    let mut mismatched = processor;
    mismatched["feature_extractor"]["hop_length"] = json!(8);
    std::fs::write(processor_path, mismatched.to_string()).unwrap();
    let Err(mismatch) = import_voxtral_realtime_input_profile(root.path()) else {
        panic!("an inconsistent processor hop was accepted");
    };
    assert!(mismatch.to_string().contains("hop 8"));
    let features = &mut mismatched["feature_extractor"];
    features["hop_length"] = json!(16);
    features["n_fft"] = json!(48);
    features["win_length"] = json!(48);
    std::fs::write(
        root.path().join("processor_config.json"),
        mismatched.to_string(),
    )
    .unwrap();
    let Err(mismatch) = import_voxtral_realtime_input_profile(root.path()) else {
        panic!("an inconsistent processor window was accepted");
    };
    assert!(
        mismatch
            .to_string()
            .contains("processor window 48 disagrees with Tekken window_size 40")
    );
    let features = &mut mismatched["feature_extractor"];
    features["n_fft"] = json!(40);
    features["win_length"] = json!(40);
    features["sampling_rate"] = json!(8000);
    std::fs::write(
        root.path().join("processor_config.json"),
        mismatched.to_string(),
    )
    .unwrap();
    let Err(mismatch) = import_voxtral_realtime_input_profile(root.path()) else {
        panic!("a sample rate with a different Nyquist frequency was accepted");
    };
    assert!(mismatch.to_string().contains("fixed 8 kHz mel limit"));
    let mut waveform = (0..65)
        .map(|i| ((i * 31 % 101) - 50) as f32 / 100.)
        .collect::<Vec<_>>();
    roundtrip_pcm16_floor(&mut waveform).unwrap();
    let plan = profile
        .padding
        .offline_plan(waveform.len().try_into().unwrap())
        .unwrap();
    assert_eq!(
        (plan.left_samples, plan.right_samples, plan.padded_samples),
        (64, 895, 1024)
    );
    let mut padded = vec![0.; plan.padded_samples];
    padded[plan.left_samples..][..waveform.len()].copy_from_slice(&waveform);
    let mel_config = LogMelConfig {
        projection: SpectrumProjection::Power,
        logarithm: MelLogarithm::default(),
        center_padding: CenterPadding::Reflect,
        frame_count: AnalysisFrameCount::HopFloor,
        window: AnalysisWindow {
            function: WindowFunction::Hann,
            sampling: WindowSampling::Periodic,
        },
        n_mels: profile.mel_bins,
        sample_rate: profile.sample_rate,
        n_fft: profile.fft_length,
        hop_length: profile.hop_length,
        win_length: profile.fft_length,
    };
    let centered = LogMelExtractor::from_config(mel_config).unwrap();
    let reference = profile.log_reference.unwrap();
    let waveform_features = centered
        .extract_with_log_reference(&padded, profile.sample_rate, reference)
        .unwrap();
    assert_eq!(waveform_features.shape(), [1, 1, 64]);
    assert_eq!(profile.mel_frames_per_token, 4);
    assert_eq!(waveform_features.data[0], -0.625);
    // Transformers 5.27.1 after the reference PCM16 WAV round trip and padding.
    for (frame, expected) in [
        -0.29075003,
        0.33293605,
        0.37232977,
        0.37176287,
        0.3714124,
        0.29020733,
        -0.48233438,
    ]
    .into_iter()
    .enumerate()
    {
        let actual = waveform_features.data[3 + frame];
        assert!(
            (actual - expected).abs() <= 5e-5,
            "log-mel frame {}: {actual} vs {expected}",
            3 + frame
        );
    }
    let admission = Arc::new(Admission::default());
    let opts = ImportOptions::default();
    let (whole, weights) =
        import_voxtral_realtime_audio_checkpoint(root.path(), admission.clone(), opts).unwrap();
    for t in &tensors[..audio_tensors] {
        let w = weights.named_initializer(&t.name).unwrap();
        assert_eq!(weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let (graph, groups) = whole.into_parts();
    assert_eq!(
        groups.iter().map(|g| g.ports.len()).collect::<Vec<_>>(),
        [1, 1, 2]
    );
    let mut audio = session(graph, weights, "none");
    let (stem, weights) =
        import_voxtral_realtime_stem_checkpoint(root.path(), admission.clone(), opts).unwrap();
    let mut stem = session(stem.into_parts().0, weights, "none");
    let (encoder, weights) =
        import_voxtral_realtime_encoder_checkpoint(root.path(), admission.clone(), opts).unwrap();
    let mut encoder = session(encoder.into_parts().0, weights, "none");
    let projector =
        import_voxtral_realtime_projector_checkpoint(root.path(), admission, opts).unwrap();
    let mut projector = session(projector.graph, projector.weights, "none");
    let prepared = [0.5, -1., 2., 3., 0.25, 1.5, -3., 1.75];
    let input = |rows: &[f32], group| {
        Tensor::from_raw(
            DataType::BFloat16,
            vec![1, 1, rows.len() / group, group],
            &voxtral_bf16_bytes(rows),
        )
        .unwrap()
    };
    let [h1, h2, k, v] = [
        Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2]).unwrap(),
        Tensor::zeros(DataType::Float32, vec![1, 3, 1, 1]).unwrap(),
        Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap(),
        Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap(),
    ];
    let mut run = |rows: &[f32], offset: i64, [h1, h2, k, v]: [&Tensor; 4]| {
        let offset = Tensor::from_raw(DataType::Int64, vec![], &offset.to_le_bytes()).unwrap();
        audio
            .run(&[
                ("input_features", &input(rows, 4)),
                ("position_offset", &offset),
                ("past_state.0.convolution", h1),
                ("past_state.1.convolution", h2),
                ("past_state.0.key", k),
                ("past_state.0.value", v),
            ])
            .unwrap()
    };
    let mut check_audio = |samples: &[f32], audio_tokens, split| {
        let stem_out = stem
            .run(&[
                ("input_features", &input(samples, 2)),
                ("past_state.0.convolution", &h1),
                ("past_state.1.convolution", &h2),
            ])
            .unwrap();
        let encoder_frames = audio_tokens * 2;
        let ids = (0..i64::try_from(encoder_frames).unwrap())
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>();
        let ids = Tensor::from_raw(DataType::Int64, vec![1, encoder_frames], &ids).unwrap();
        let encoded = encoder
            .run(&[
                ("inputs_embeds", &stem_out[0]),
                ("position_ids", &ids),
                ("past_state.0.key", &k),
                ("past_state.0.value", &v),
            ])
            .unwrap();
        let packed = Tensor::from_raw(
            DataType::BFloat16,
            vec![1, audio_tokens, 2, 3],
            encoded[0].as_bytes(),
        )
        .unwrap();
        let projected = projector.run(&[("audio_hidden_states", &packed)]).unwrap();
        let all = run(samples, 0, [&h1, &h2, &k, &v]);
        assert_eq!(all[0].shape, [1, audio_tokens, 4]);
        for (actual, expected) in all.iter().zip([
            &projected[0],
            &stem_out[1],
            &stem_out[2],
            &encoded[1],
            &encoded[2],
        ]) {
            assert_eq!(actual.shape, expected.shape);
            assert_eq!(actual.as_bytes(), expected.as_bytes());
        }
        let first = run(&samples[..split], 0, [&h1, &h2, &k, &v]);
        let second = run(
            &samples[split..],
            i64::try_from(split / 2).unwrap(),
            [&first[1], &first[2], &first[3], &first[4]],
        );
        let joined = [first[0].as_bytes(), second[0].as_bytes()].concat();
        assert_eq!(joined, all[0].as_bytes());
        for (actual, expected) in second[1..].iter().zip(&all[1..]) {
            assert_eq!(actual.as_bytes(), expected.as_bytes());
        }
        all
    };
    check_audio(&prepared, 2, 4);
    let offline = check_audio(&waveform_features.data, 16, 8);
    assert_eq!(
        offline[0].shape[1],
        plan.padded_samples / profile.padding.samples_per_token
    );
    voxtral_realtime_text::assert_waveform_generation(
        root.path(),
        &profile.padding,
        plan.streaming_pad_tokens,
        &offline[0],
        |start, count| voxtral_realtime_text::audio_rows(&offline[0], start, count),
    );

    let live = profile.streaming_plan().unwrap();
    let mut wave = (0..129)
        .map(|i| ((i * 31 % 101) as f32 - 50.) / 100.)
        .collect::<Vec<_>>();
    assert!(wave.len() < live.first_samples);
    let end = profile
        .streaming_end(wave.len().try_into().unwrap())
        .unwrap();
    wave.resize(wave.len() + end.right_samples, 0.);
    let mut live_pcm = vec![0.; live.left_samples];
    live_pcm.extend_from_slice(&wave);
    let uncentered = LogMelExtractor::from_config(LogMelConfig {
        center_padding: CenterPadding::None,
        frame_count: AnalysisFrameCount::CompleteWindows,
        ..mel_config
    })
    .unwrap();
    let prefill = live.first_mel_frames / profile.mel_frames_per_token;
    let frames = (prefill + end.continuation_count) * profile.mel_frames_per_token;
    let continuous = centered
        .extract_with_log_reference(&live_pcm, profile.sample_rate, reference)
        .unwrap();
    let all = run(&continuous.data[..frames], 0, [&h1, &h2, &k, &v]);
    let mut state = [h1, h2, k, v];
    voxtral_realtime_text::assert_waveform_generation(
        root.path(),
        &profile.padding,
        profile.padding.left_pad_tokens + profile.padding.delay_tokens,
        &all[0],
        |start, count| {
            let features = if start == 0 {
                assert_eq!(count, prefill);
                centered.extract_with_log_reference(
                    &live_pcm[..live.left_samples + live.first_samples],
                    profile.sample_rate,
                    reference,
                )
            } else {
                assert_eq!(count, 1);
                let range = live.continuation_range(start - prefill).unwrap();
                uncentered.extract_with_log_reference(
                    &wave[range.start..range.end - profile.hop_length],
                    profile.sample_rate,
                    reference,
                )
            }
            .unwrap();
            assert_eq!(features.n_frames, count * profile.mel_frames_per_token);
            let chunk = run(
                &features.data,
                i64::try_from(start * 2).unwrap(),
                state.each_ref(),
            );
            let expected = voxtral_realtime_text::audio_rows(&all[0], start, count);
            assert_eq!(chunk[0].shape, expected.shape);
            assert_eq!(chunk[0].as_bytes(), expected.as_bytes());
            state = std::array::from_fn(|i| chunk[i + 1].clone());
            chunk[0].clone()
        },
    );
    for (actual, expected) in state.iter().zip(&all[1..]) {
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
}

#[test]
fn voxtral_offline_adds_original_float32_positions_before_bf16_rounding() {
    use onnx_transformers_importer::{
        import_voxtral_audio_checkpoint, import_voxtral_encoder_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"voxtral", "torch_dtype":"bfloat16",
        "audio_config":{"model_type":"voxtral_encoder","hidden_size":2,"intermediate_size":4,
            "max_source_positions":2,"num_mel_bins":1,"num_attention_heads":1,"num_hidden_layers":1},
        "text_config":{"hidden_size":2}, "projector_hidden_act":"relu",
    });
    let bf = |x: f32| half::bf16::from_f32(x).to_f32();
    let enc = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let mut tensors = Vec::new();
    let mut add = |key: &str, shape: &[usize], data: &[f32]| {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        tensors.push(SourceTensor {
            name: format!("audio_tower.{key}"),
            shape: shape.to_vec(),
            dtype: "BF16",
            bytes: enc(data),
        });
    };
    add("conv1.weight", &[2, 1, 3], &[0.; 6]);
    add("conv1.bias", &[2], &[0.; 2]);
    add("conv2.weight", &[2, 2, 3], &[0.; 12]);
    add("conv2.bias", &[2], &[0.5, -1.]);
    for norm in [
        "layer_norm",
        "layers.0.self_attn_layer_norm",
        "layers.0.final_layer_norm",
    ] {
        add(&format!("{norm}.weight"), &[2], &[1., 1.]);
        add(&format!("{norm}.bias"), &[2], &[0., 0.]);
    }
    for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
        add(
            &format!("layers.0.self_attn.{proj}.weight"),
            &[2, 2],
            &[0.; 4],
        );
        if proj != "k_proj" {
            add(&format!("layers.0.self_attn.{proj}.bias"), &[2], &[0.; 2]);
        }
    }
    add("layers.0.fc1.weight", &[4, 2], &[0.; 8]);
    add("layers.0.fc1.bias", &[4], &[0.; 4]);
    add("layers.0.fc2.weight", &[2, 4], &[0.; 8]);
    add("layers.0.fc2.bias", &[2], &[0.; 2]);
    let positions = [-0.344f32, 0.1605, -0.348, 0.157];
    tensors.push(SourceTensor {
        name: "audio_tower.embed_positions.weight".into(),
        shape: vec![2, 2],
        dtype: "F32",
        bytes: positions.into_iter().flat_map(f32::to_le_bytes).collect(),
    });
    tensors.extend([
        SourceTensor {
            name: "multi_modal_projector.linear_1.weight".into(),
            shape: vec![2, 4],
            dtype: "BF16",
            bytes: enc(&[1., 0., 0., 0., 0., 0., 0., 1.]),
        },
        SourceTensor {
            name: "multi_modal_projector.linear_2.weight".into(),
            shape: vec![2, 2],
            dtype: "BF16",
            bytes: enc(&[1., 0., 0., 1.]),
        },
    ]);
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_voxtral_audio_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(m.audio_tokens_per_clip, 1);
    for t in &tensors {
        let w = m.weights.named_initializer(&t.name).unwrap();
        assert_eq!(m.weights.bytes(w.weight()).unwrap(), t.bytes);
        assert!(m.weights.external_mmap_provenance(w.weight()).is_some());
    }
    let conv = [bf(0.34573123), bf(-0.15865526)];
    let norm = |p: &[f32], lane: usize| {
        let x = [bf(conv[0] + p[0]), bf(conv[1] + p[1])];
        let mean = (x[0] + x[1]) * 0.5;
        let var = ((x[0] - mean).powi(2) + (x[1] - mean).powi(2)) * 0.5;
        bf((x[lane] - mean) / (var + 1e-5).sqrt())
    };
    let expect = [norm(&positions[..2], 0), norm(&positions[2..], 1)];
    assert_ne!(
        expect,
        [
            norm(
                &positions[..2].iter().copied().map(bf).collect::<Vec<_>>(),
                0
            ),
            norm(
                &positions[2..].iter().copied().map(bf).collect::<Vec<_>>(),
                1
            )
        ]
    );
    let input = Tensor::zeros(DataType::BFloat16, vec![1, 1, 4]).unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[("input_features", &input)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 2]);
    assert_eq!(out[0].as_bytes(), enc(&expect.map(|v| v.max(0.))));

    let standalone = tempfile::tempdir().unwrap();
    let mut audio_cfg = cfg["audio_config"].clone();
    audio_cfg["architectures"] = json!(["VoxtralEncoder"]);
    audio_cfg["dtype"] = json!("bfloat16");
    let bare_tensors = tensors
        .iter()
        .filter_map(|tensor| {
            Some(SourceTensor {
                name: tensor.name.strip_prefix("audio_tower.")?.into(),
                shape: tensor.shape.clone(),
                dtype: tensor.dtype,
                bytes: tensor.bytes.clone(),
            })
        })
        .collect::<Vec<_>>();
    write_checkpoint(standalone.path(), &audio_cfg, &bare_tensors, true);
    let (graph, weights) = import_voxtral_encoder_checkpoint(
        standalone.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    for tensor in &bare_tensors {
        let weight = weights.named_initializer(&tensor.name).unwrap();
        assert_eq!(weights.bytes(weight.weight()).unwrap(), tensor.bytes);
        assert!(weights.external_mmap_provenance(weight.weight()).is_some());
    }
    let raw = session(graph, weights, "none")
        .run(&[("input_features", &input)])
        .unwrap();
    assert_eq!(raw[0].shape, [1, 2, 2]);
    assert_eq!(raw[0].dtype, DataType::BFloat16);
    assert_eq!(
        raw[0].as_bytes(),
        enc(&[
            expect[0],
            norm(&positions[..2], 1),
            norm(&positions[2..], 0),
            expect[1],
        ])
    );
}

#[test]
fn voxtral_projector_packs_every_frame_group_in_clip_order() {
    use onnx_transformers_importer::{
        import_voxtral_projector_checkpoint, import_voxtral_realtime_projector_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type":"voxtral", "architectures":["VoxtralForConditionalGeneration"],"torch_dtype":"bfloat16",
        "audio_config":{"model_type":"voxtral_encoder","hidden_size":1,"intermediate_size":2,"max_source_positions":4},
        "text_config":{"hidden_size":2}, "projector_hidden_act":"relu",
    });
    let enc = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let tensors = [
        SourceTensor {
            name: "multi_modal_projector.linear_1.weight".into(),
            shape: vec![2, 2],
            dtype: "BF16",
            bytes: enc(&[1., 0., 0., -1.]),
        },
        SourceTensor {
            name: "language_model.model.embed_tokens.weight".into(),
            shape: vec![1, 2],
            dtype: "BF16",
            bytes: enc(&[1., 2.]),
        },
        SourceTensor {
            name: "multi_modal_projector.linear_2.weight".into(),
            shape: vec![2, 2],
            dtype: "BF16",
            bytes: enc(&[0., 1., 1., 0.]),
        },
    ];
    write_checkpoint(root.path(), &cfg, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let import = || {
        import_voxtral_projector_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
    };
    let m = import().unwrap();
    assert_eq!(m.audio_tokens_per_clip, 2);
    assert_eq!(m.dtype, DataType::BFloat16);
    for t in [&tensors[0], &tensors[2]] {
        let w = m.weights.named_initializer(&t.name).unwrap();
        assert!(m.weights.external_mmap_provenance(w.weight()).is_some());
        assert_eq!(m.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let states = Tensor::from_raw(
        DataType::BFloat16,
        vec![2, 4, 1],
        &enc(&[1., -2., 3., 4., -5., -6., 7., -8.]),
    )
    .unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[("audio_hidden_states", &states)])
        .unwrap();
    assert_eq!(out[0].shape, [4, 2]);
    assert_eq!(out[0].as_bytes(), enc(&[2., 1., 0., 3., 6., 0., 8., 7.]));
    cfg["audio_config"]["max_source_positions"] = json!(3);
    write_config(root.path(), &cfg);
    assert!(format!("{:#}", import().err().unwrap()).contains("complete frame groups"));
    let realtime = json!({
        "model_type":"voxtral_realtime", "architectures":["VoxtralRealtimeForConditionalGeneration"],
        "dtype":"bfloat16", "projector_hidden_act":"relu", "downsample_factor":2,
        "audio_config":{"model_type":"voxtral_realtime_encoder","hidden_size":1},
        "text_config":{"model_type":"voxtral_realtime_text","hidden_size":2},
    });
    write_config(root.path(), &realtime);
    let m = import_voxtral_realtime_projector_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    assert_eq!(m.frames_per_token.get(), 2);
    let mut m = session(m.graph, m.weights, "none");
    for (groups, rows, expected) in [
        (
            2,
            &[1., -2., 3., 4., -5., -6., 7., -8.][..],
            &[2., 1., 0., 3., 6., 0., 8., 7.][..],
        ),
        (1, &[3., 4., 7., -8.][..], &[0., 3., 8., 7.][..]),
    ] {
        let states =
            Tensor::from_raw(DataType::BFloat16, vec![2, groups, 2, 1], &enc(rows)).unwrap();
        let out = m.run(&[("audio_hidden_states", &states)]).unwrap();
        assert_eq!(out[0].shape, [2, groups, 2]);
        assert_eq!(out[0].as_bytes(), enc(expected));
    }
}

#[test]
fn step3p7_attention_context_replays_typed_kv_with_local_causality() {
    use onnx_transformers_importer::import_step3p7_attention_context_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type":"step3p7", "image_token_id":3, "text_config":{
            "model_type":"step3p5", "hidden_size":2, "vocab_size":4, "dtype":"bfloat16",
            "num_hidden_layers":2, "head_dim":1, "max_position_embeddings":8,
            "num_attention_heads":2, "num_attention_groups":1,
            "layer_types":["full_attention","sliding_attention"], "sliding_window":2,
            "attention_other_setting":{"num_attention_heads":2,"num_attention_groups":1},
        },
    });
    write_config(root.path(), &config);
    let bf = |x: f32| half::bf16::from_f32(x).to_f32();
    let enc = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let q: [[f32; 2]; 3] = [[0., 1.], [0., 1.], [0., -1.]];
    let k = [0., 1., 2.];
    let v = [1., 3., 8.];
    for layer in 0..2 {
        let artifact = import_step3p7_attention_context_checkpoint(
            root.path(),
            ImportOptions::default(),
            layer,
        )
        .unwrap();
        let (graph, groups) = artifact.into_parts();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].ports.len(), 2);
        assert!(groups[0].ports.iter().all(|p| p.layer == Some(layer)));
        let mut m = session(graph, Arc::new(WeightStore::new()), "none");
        let pk = format!("past_key_values.{layer}.key");
        let pv = format!("past_key_values.{layer}.value");
        let mut key = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 1]).unwrap();
        let mut value = key.clone();
        for (start, end) in [(0, 2), (2, 3)] {
            let n = end - start;
            let q_tensor = Tensor::from_raw(
                DataType::BFloat16,
                vec![1, n, 2, 1],
                &enc(&q[start..end].concat()),
            )
            .unwrap();
            let k_tensor =
                Tensor::from_raw(DataType::BFloat16, vec![1, n, 1, 1], &enc(&k[start..end]))
                    .unwrap();
            let v_tensor =
                Tensor::from_raw(DataType::BFloat16, vec![1, n, 1, 1], &enc(&v[start..end]))
                    .unwrap();
            let out = m
                .run(&[
                    ("query", &q_tensor),
                    ("key", &k_tensor),
                    ("value", &v_tensor),
                    (&pk, &key),
                    (&pv, &value),
                ])
                .unwrap();
            let expected: Vec<_> = (start..end)
                .flat_map(|i| {
                    q[i].into_iter().map(move |q| {
                        let first = if layer == 1 {
                            (i + 1).saturating_sub(2)
                        } else {
                            0
                        };
                        let exps: Vec<_> = k[first..=i].iter().map(|&k| (q * k).exp()).collect();
                        let sum: f32 = exps.iter().sum();
                        bf(exps
                            .iter()
                            .zip(&v[first..=i])
                            .map(|(p, v)| bf(p / sum) * v)
                            .sum())
                    })
                })
                .collect();
            assert_eq!(out[0].shape, [1, n, 2]);
            assert_eq!(out[0].as_bytes(), enc(&expected));
            assert_eq!(out[1].to_vec_f32(), k[..end]);
            assert_eq!(out[2].to_vec_f32(), v[..end]);
            key = out[1].clone();
            value = out[2].clone();
        }
    }
}

#[test]
fn step3p7_qkv_normalizes_each_head_after_projection_rounding() {
    check_step3p7_block(false);
}

#[test]
fn step3p7_routed_block_matches_separate_experts_and_shared_ffn() {
    check_step3p7_block(true);
}

fn check_step3p7_block(routed: bool) {
    use onnx_transformers_importer::{
        import_step3p7_attention_checkpoint, import_step3p7_attention_context_checkpoint,
        import_step3p7_attention_readout_checkpoint,
    };
    use onnx_transformers_importer::{
        import_step3p7_dense_block_checkpoint, import_step3p7_feed_forward_checkpoint,
    };
    use onnx_transformers_importer::{
        import_step3p7_experts_checkpoint, import_step3p7_routed_block_checkpoint,
        import_step3p7_router_checkpoint,
    };
    use onnx_transformers_importer::{
        import_step3p7_qkv_checkpoint, import_step3p7_rotary_qkv_checkpoint,
    };
    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type":"step3p7", "image_token_id":3, "text_config":{
            "model_type":"step3p5", "hidden_size":2, "vocab_size":4, "dtype":"bfloat16",
            "num_hidden_layers":1, "head_dim":2, "layer_types":["sliding_attention"],
            "num_attention_heads":2, "num_attention_groups":1,
            "max_position_embeddings":8, "sliding_window":2, "use_head_wise_attn_gate":true,
            "intermediate_size":1,
            "rope_theta":[10000], "partial_rotary_factors":[1.],
            "rope_scaling":{"rope_type":"llama3","original_max_position_embeddings":2,"low_freq_factor":1.,"high_freq_factor":4.,"factor":2.},
            "yarn_only_types":["full_attention"],
            "attention_other_setting":{"num_attention_heads":2,"num_attention_groups":1},
        },
    });
    if routed {
        let text = cfg["text_config"].as_object_mut().unwrap();
        text.extend(
            json!({
                "moe_layers_enum":[0], "share_expert_dim":1, "moe_num_experts":2,
                "moe_top_k":1, "moe_intermediate_size":1, "need_fp32_gate":true,
                "use_moe_router_bias":true, "moe_router_activation":"sigmoid",
                "swiglu_limits":[1.],
            })
            .as_object()
            .unwrap()
            .clone(),
        );
    }
    let enc = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let round = |x| half::bf16::from_f32(x).to_f32();
    let source = [
        (
            "q_proj",
            vec![4, 2],
            vec![1., 0., 0.75, 1.125, -1., 0.5, 0.25, -0.75],
        ),
        ("k_proj", vec![2, 2], vec![0.5, 0.25, 0.75, -0.5]),
        ("v_proj", vec![2, 2], vec![0., 1., 1., 0.]),
        ("q_norm", vec![2], vec![0.75, -0.375]),
        ("k_norm", vec![2], vec![-0.5, 0.25]),
        ("g_proj", vec![2, 2], vec![1., 0., 0., 1.]),
        ("o_proj", vec![2, 4], vec![1., 0., 1., 0., 0., 1., 0., -1.]),
    ];
    let mut tensors: Vec<_> = source
        .iter()
        .map(|(key, shape, values)| SourceTensor {
            name: format!("model.layers.0.self_attn.{key}.weight"),
            shape: shape.clone(),
            dtype: "BF16",
            bytes: enc(values),
        })
        .collect();
    for (role, shape, x) in [
        ("input_layernorm.weight", vec![2], [0.25, -0.5]),
        ("post_attention_layernorm.weight", vec![2], [-0.25, 0.5]),
        ("mlp.gate_proj.weight", vec![1, 2], [1., 0.]),
        ("mlp.up_proj.weight", vec![1, 2], [0., 1.]),
        ("mlp.down_proj.weight", vec![2, 1], [0.5, -1.]),
    ] {
        tensors.push(SourceTensor {
            name: format!("model.layers.0.{role}"),
            shape,
            dtype: "BF16",
            bytes: enc(&x),
        });
    }
    if routed {
        for tensor in &mut tensors {
            tensor.name = tensor.name.replace(".mlp.", ".share_expert.");
        }
        for (role, shape, values) in [
            ("gate.weight", vec![2, 2], [1., 0., 0., 1.]),
            ("gate_proj.weight", vec![2, 1, 2], [1., 0., 0., 1.]),
            ("up_proj.weight", vec![2, 1, 2], [0., 1., 1., 0.]),
            ("down_proj.weight", vec![2, 2, 1], [0.5, -1., 0.75, 1.]),
        ] {
            tensors.push(SourceTensor {
                name: format!("model.layers.0.moe.{role}"),
                shape,
                dtype: "BF16",
                bytes: enc(&values),
            });
        }
        tensors.push(SourceTensor {
            name: "model.layers.0.moe.router_bias".into(),
            shape: vec![2],
            dtype: "F32",
            bytes: [0.25f32, 0.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        });
    }
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_step3p7_qkv_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        0,
    )
    .unwrap();
    for t in &tensors[..5] {
        let w = m.weights.named_initializer(&t.name).unwrap();
        assert!(m.weights.external_mmap_provenance(w.weight()).is_some());
        assert_eq!(m.weights.bytes(w.weight()).unwrap(), t.bytes);
    }
    let x = [1.125f32, -2.25];
    let input = Tensor::from_raw(DataType::BFloat16, vec![1, 1, 2], &enc(&x)).unwrap();
    let out = session(m.graph, m.weights, "none")
        .run(&[("hidden_states", &input)])
        .unwrap();
    for (i, o) in out.iter().enumerate() {
        let heads = if i == 0 { 2 } else { 1 };
        assert_eq!(o.shape, [1, 1, heads, 2]);
        assert_eq!(o.dtype, DataType::BFloat16);
        let mut expected: Vec<_> = source[i]
            .2
            .chunks_exact(2)
            .map(|w| round(w[0] * x[0] + w[1] * x[1]))
            .collect();
        if i < 2 {
            for head in expected.chunks_exact_mut(2) {
                let rms = ((head[0] * head[0] + head[1] * head[1]) * 0.5 + 1e-5).sqrt();
                for (v, scale) in head.iter_mut().zip(&source[i + 3].2) {
                    *v = round(*v / rms * (1. + scale));
                }
            }
        }
        assert_eq!(o.as_bytes(), enc(&expected));
    }
    for (kind, angle) in [("sliding_attention", 1.0_f32), ("full_attention", 0.5)] {
        cfg["text_config"]["layer_types"] = json!([kind]);
        write_config(root.path(), &cfg);
        let m = import_step3p7_rotary_qkv_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            0,
        )
        .unwrap();
        let pos = Tensor::from_i64(&[1, 1], &[1]).unwrap();
        let rotated = session(m.graph, m.weights, "none")
            .run(&[("hidden_states", &input), ("position_ids", &pos)])
            .unwrap();
        let (s, c) = angle.sin_cos();
        let (s, c) = (round(s), round(c));
        for (source, actual) in out[..2].iter().zip(&rotated[..2]) {
            let expected: Vec<_> = source
                .as_bytes()
                .chunks_exact(4)
                .flat_map(|x| {
                    let a = half::bf16::from_le_bytes([x[0], x[1]]).to_f32();
                    let b = half::bf16::from_le_bytes([x[2], x[3]]).to_f32();
                    [
                        round(round(a * c) - round(b * s)),
                        round(round(b * c) + round(a * s)),
                    ]
                })
                .collect();
            assert_eq!(source.shape, actual.shape);
            assert_eq!(actual.as_bytes(), enc(&expected));
        }
        assert_eq!(rotated[2].as_bytes(), out[2].as_bytes());
        let opts = ImportOptions::default();
        let admission = Arc::new(Admission::default());
        let readout =
            import_step3p7_attention_readout_checkpoint(root.path(), admission.clone(), opts, 0)
                .unwrap();
        let (context, _) = import_step3p7_attention_context_checkpoint(root.path(), opts, 0)
            .unwrap()
            .into_parts();
        let (combined, weights) =
            import_step3p7_attention_checkpoint(root.path(), admission, opts, 0).unwrap();
        let (graph, groups) = combined.into_parts();
        assert_eq!(groups[0].ports.len(), 2);
        let mut combined = session(graph, weights, "none");
        let import_block = if routed {
            import_step3p7_routed_block_checkpoint
        } else {
            import_step3p7_dense_block_checkpoint
        };
        let (block, weights) =
            import_block(root.path(), Arc::new(Admission::default()), opts, 0).unwrap();
        let (block, state) = block.into_parts();
        assert_eq!(state[0].ports.len(), 2);
        let mut block = session(block, weights, "none");
        let ffn = import_step3p7_feed_forward_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            opts,
            0,
        )
        .unwrap();
        let mut ffn = session(ffn.graph, ffn.weights, "none");
        let mut experts = routed.then(|| {
            let router = import_step3p7_router_checkpoint(
                root.path(),
                Arc::new(Admission::default()),
                opts,
                0,
            )
            .unwrap();
            let bank = import_step3p7_experts_checkpoint(
                root.path(),
                Arc::new(Admission::default()),
                opts,
                0,
            )
            .unwrap();
            (
                session(router.graph, router.weights, "none"),
                session(bank.graph, bank.weights, "none"),
            )
        });
        let mut context = session(context, Arc::new(WeightStore::new()), "none");
        let mut readout = session(readout.graph, readout.weights, "none");
        let rotated_2 = import_step3p7_rotary_qkv_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            opts,
            0,
        )
        .unwrap();
        let mut rotate = session(rotated_2.graph, rotated_2.weights, "none");
        let mut key = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap();
        let mut value = key.clone();
        let mut block_key = key.clone();
        let mut block_value = key.clone();
        let decode = |x: &Tensor| {
            std::array::from_fn(|i| {
                half::bf16::from_le_bytes([x.as_bytes()[i * 2], x.as_bytes()[i * 2 + 1]]).to_f32()
            })
        };
        let norm = |x: [f32; 2], scale: [f32; 2]| {
            let rms = ((x[0] * x[0] + x[1] * x[1]) * 0.5 + 1e-5).sqrt();
            std::array::from_fn::<_, 2, _>(|i| round(x[i] / rms * (1. + scale[i])))
        };
        for step in 0..3 {
            let pos = Tensor::from_i64(&[1, 1], &[step]).unwrap();
            let input = Tensor::from_raw(
                DataType::BFloat16,
                vec![1, 1, 2],
                &enc(&[1.125 - step as f32, -2.25]),
            )
            .unwrap();
            let kv = [
                ("past_key_values.0.key", &key),
                ("past_key_values.0.value", &value),
            ];
            let p = rotate
                .run(&[("hidden_states", &input), ("position_ids", &pos)])
                .unwrap();
            let ctx = context
                .run(&[
                    ("query", &p[0]),
                    ("key", &p[1]),
                    ("value", &p[2]),
                    kv[0],
                    kv[1],
                ])
                .unwrap();
            let expected = readout
                .run(&[("hidden_states", &input), ("attention_context", &ctx[0])])
                .unwrap();
            let actual = combined
                .run(&[
                    ("hidden_states", &input),
                    ("position_ids", &pos),
                    kv[0],
                    kv[1],
                ])
                .unwrap();
            assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
            assert_eq!(actual[1].as_bytes(), ctx[1].as_bytes());
            assert_eq!(actual[2].as_bytes(), ctx[2].as_bytes());
            key = actual[1].clone();
            value = actual[2].clone();
            let x = decode(&input);
            let ai = Tensor::from_raw(
                DataType::BFloat16,
                vec![1, 1, 2],
                &enc(&norm(x, [0.25, -0.5])),
            )
            .unwrap();
            let block_kv = [
                ("past_key_values.0.key", &block_key),
                ("past_key_values.0.value", &block_value),
            ];
            let attn = combined
                .run(&[
                    ("hidden_states", &ai),
                    ("position_ids", &pos),
                    block_kv[0],
                    block_kv[1],
                ])
                .unwrap();
            let y = decode(&attn[0]);
            let residual = std::array::from_fn(|i| round(x[i] + y[i]));
            let fi = Tensor::from_raw(
                DataType::BFloat16,
                vec![1, 1, 2],
                &enc(&norm(residual, [-0.25, 0.5])),
            )
            .unwrap();
            let mut f = decode(&ffn.run(&[("hidden_states", &fi)]).unwrap()[0]);
            if let Some((router, experts)) = &mut experts {
                let route = router.run(&[("hidden_states", &fi)]).unwrap();
                let y = experts
                    .run(&[
                        ("hidden_states", &fi),
                        ("selected_experts", &route[0]),
                        ("routing_weights", &route[1]),
                    ])
                    .unwrap();
                for (f, y) in f.iter_mut().zip(decode(&y[0])) {
                    *f = round(*f + y);
                }
            }
            let expected = std::array::from_fn::<_, 2, _>(|i| round(residual[i] + f[i]));
            let out = block
                .run(&[
                    ("hidden_states", &input),
                    ("position_ids", &pos),
                    block_kv[0],
                    block_kv[1],
                ])
                .unwrap();
            assert_eq!(out[0].as_bytes(), enc(&expected));
            assert_eq!(out[1].as_bytes(), attn[1].as_bytes());
            assert_eq!(out[2].as_bytes(), attn[2].as_bytes());
            block_key = out[1].clone();
            block_value = out[2].clone();
        }
    }
    if routed {
        check_step3p7_decoder_stack(root.path(), cfg, tensors, &enc);
    }
}

fn check_step3p7_decoder_stack(
    root: &Path,
    mut cfg: Value,
    mut tensors: Vec<SourceTensor>,
    enc: &impl Fn(&[f32]) -> Vec<u8>,
) {
    use onnx_transformers_importer::{
        import_step3p7_decoder_checkpoint, import_step3p7_dense_block_checkpoint,
        import_step3p7_readout_checkpoint, import_step3p7_routed_block_checkpoint,
    };
    let text = cfg["text_config"].as_object_mut().unwrap();
    text["num_hidden_layers"] = json!(2);
    text["layer_types"] = json!(["sliding_attention", "full_attention"]);
    text["rope_theta"] = json!([10000, 10000]);
    text["partial_rotary_factors"] = json!([1., 1.]);
    text["swiglu_limits"] = json!([1., 0.]);
    let dense: Vec<_> = tensors
        .iter()
        .filter(|t| !t.name.contains(".moe."))
        .cloned()
        .map(|mut t| {
            t.name = t
                .name
                .replace("model.layers.0.", "model.layers.1.")
                .replace(".share_expert.", ".mlp.");
            t
        })
        .collect();
    tensors.extend(dense);
    tensors.extend([
        SourceTensor {
            name: "model.norm.weight".into(),
            shape: vec![2],
            dtype: "BF16",
            bytes: enc(&[0.25, -0.5]),
        },
        SourceTensor {
            name: HEAD_KEY.into(),
            shape: vec![4, 2],
            dtype: "BF16",
            bytes: enc(&[1., 0., 0., 1., 0.5, 1., -1., 0.5]),
        },
        SourceTensor {
            name: "model.layers.2.optional_proposal.weight".into(),
            shape: vec![1],
            dtype: "BF16",
            bytes: enc(&[1.]),
        },
    ]);
    write_checkpoint(root, &cfg, &tensors, true);
    let admission = Arc::new(Admission::default());
    let opts = ImportOptions::default();
    let (artifact, weights) =
        import_step3p7_decoder_checkpoint(root, admission.clone(), opts).unwrap();
    assert!(
        weights
            .named_initializer("model.layers.2.optional_proposal.weight")
            .is_none()
    );
    let (graph, groups) = artifact.into_parts();
    assert_eq!(groups.len(), 2);
    for (layer, group) in groups.iter().enumerate() {
        assert_eq!(group.ports.len(), 2);
        assert!(group.ports.iter().all(|p| p.layer == Some(layer)));
    }
    let mut stack = session(graph, weights, "none");
    let mut stages = [
        import_step3p7_routed_block_checkpoint,
        import_step3p7_dense_block_checkpoint,
    ]
    .into_iter()
    .enumerate()
    .map(|(layer, import)| {
        let (graph, weights) = import(root, admission.clone(), opts, layer).unwrap();
        session(graph.into_parts().0, weights, "none")
    })
    .collect::<Vec<_>>();
    let head = import_step3p7_readout_checkpoint(root, admission, opts).unwrap();
    let mut head = session(head.graph, head.weights, "none");
    let empty = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 2]).unwrap();
    let mut cache = [empty.clone(), empty.clone(), empty.clone(), empty];
    let names = [
        "past_key_values.0.key",
        "past_key_values.0.value",
        "past_key_values.1.key",
        "past_key_values.1.value",
    ];
    let all_hidden: Vec<_> = (0..6)
        .flat_map(|step| [0.5 + step as f32, -2.25 + 0.5 * step as f32])
        .collect();
    let all_hidden = Tensor::from_f32(&[1, 6, 2], &all_hidden).unwrap();
    let all_positions = Tensor::from_i64(&[1, 6], &[0, 1, 2, 3, 4, 5]).unwrap();
    let one_shot_inputs: Vec<_> = [
        ("inputs_embeds", &all_hidden),
        ("position_ids", &all_positions),
    ]
    .into_iter()
    .chain(names.iter().copied().zip(&cache))
    .collect();
    let one_shot = stack.run(&one_shot_inputs).unwrap();
    assert_eq!(one_shot[0].shape, [1, 6, 4]);
    let mut replay_logits = Vec::new();
    for (start, end) in [(0, 3), (3, 4), (4, 6)] {
        let tokens = end - start;
        let x: Vec<_> = (start..end)
            .flat_map(|step| [0.5 + step as f32, -2.25 + 0.5 * step as f32])
            .collect();
        let positions: Vec<_> = (start as i64..end as i64).collect();
        let pos = Tensor::from_i64(&[1, tokens], &positions).unwrap();
        let x_f32 = Tensor::from_f32(&[1, tokens, 2], &x).unwrap();
        let kv = names.iter().copied().zip(&cache);
        let inputs: Vec<_> = [("inputs_embeds", &x_f32), ("position_ids", &pos)]
            .into_iter()
            .chain(kv)
            .collect();
        let actual = stack.run(&inputs).unwrap();
        let mut hidden =
            Tensor::from_raw(DataType::BFloat16, vec![1, tokens, 2], &enc(&x)).unwrap();
        for (i, stage) in stages.iter_mut().enumerate() {
            let j = i * 2;
            let out = stage
                .run(&[
                    ("hidden_states", &hidden),
                    ("position_ids", &pos),
                    (names[j], &cache[j]),
                    (names[j + 1], &cache[j + 1]),
                ])
                .unwrap();
            hidden = out[0].clone();
            assert_eq!(actual[j + 1].shape, [1, 1, end, 2]);
            assert_eq!(actual[j + 2].shape, [1, 1, end, 2]);
            assert_eq!(actual[j + 1].as_bytes(), out[1].as_bytes());
            assert_eq!(actual[j + 2].as_bytes(), out[2].as_bytes());
        }
        let expected = head.run(&[("hidden_states", &hidden)]).unwrap();
        assert_eq!(actual[0].shape, [1, tokens, 4]);
        assert_eq!(actual[0].as_bytes(), expected[0].as_bytes());
        replay_logits.extend_from_slice(actual[0].as_bytes());
        cache.clone_from_slice(&actual[1..]);
    }
    assert_eq!(replay_logits, one_shot[0].as_bytes());
    for (actual, expected) in cache.iter().zip(&one_shot[1..]) {
        assert_eq!(actual.as_bytes(), expected.as_bytes());
    }
}

#[test]
fn step3p7_attention_readout_gates_each_head_before_projection() {
    use onnx_transformers_importer::import_step3p7_attention_readout_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"step3p7", "image_token_id":3, "text_config":{
            "model_type":"step3p5", "hidden_size":2, "vocab_size":4, "dtype":"bfloat16",
            "num_hidden_layers":2, "num_attention_heads":1, "head_dim":2,
            "layer_types":["full_attention","sliding_attention"], "use_head_wise_attn_gate":true,
            "attention_other_setting":{"attention_type":"sliding_attention","num_attention_heads":2}
        },
    });
    let enc = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let round = |x| half::bf16::from_f32(x).to_f32();
    let tensors = [
        SourceTensor {
            name: "model.layers.0.self_attn.g_proj.weight".into(),
            shape: vec![1, 2],
            dtype: "BF16",
            bytes: enc(&[1., 0.]),
        },
        SourceTensor {
            name: "model.layers.0.self_attn.o_proj.weight".into(),
            shape: vec![2, 2],
            dtype: "BF16",
            bytes: enc(&[1., 0., 0., 1.]),
        },
        SourceTensor {
            name: "model.layers.1.self_attn.g_proj.weight".into(),
            shape: vec![2, 2],
            dtype: "BF16",
            bytes: enc(&[1., 0., 0., 1.]),
        },
        SourceTensor {
            name: "model.layers.1.self_attn.o_proj.weight".into(),
            shape: vec![2, 4],
            dtype: "BF16",
            bytes: enc(&[1., 0., 1., 0., 0., 1., 0., -1.]),
        },
    ];
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let hidden = Tensor::from_raw(DataType::BFloat16, vec![1, 1, 2], &enc(&[1., -2.])).unwrap();
    for heads in 1..=2 {
        let m = import_step3p7_attention_readout_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            heads - 1,
        )
        .unwrap();
        assert_eq!([m.heads.get(), m.head_width.get()], [heads, 2]);
        for tensor in &tensors[2 * (heads - 1)..][..2] {
            let bound = m.weights.named_initializer(&tensor.name).unwrap();
            assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
            assert_eq!(m.weights.bytes(bound.weight()).unwrap(), tensor.bytes);
        }
        let p = |x: f32| round(1. / (1. + (-x).exp()));
        let left = [round(2. * p(1.)), round(-3. * p(1.))];
        let expected = if heads == 1 {
            left
        } else {
            [
                round(left[0] + round(4. * p(-2.))),
                round(left[1] - round(5. * p(-2.))),
            ]
        };
        let ctx = Tensor::from_raw(
            DataType::BFloat16,
            vec![1, 1, heads * 2],
            &enc(&[2., -3., 4., 5.][..heads * 2]),
        )
        .unwrap();
        let out = session(m.graph, m.weights, "none")
            .run(&[("hidden_states", &hidden), ("attention_context", &ctx)])
            .unwrap();
        assert_eq!(out[0].shape, [1, 1, 2]);
        assert_eq!(out[0].as_bytes(), enc(&expected));
    }
}

#[test]
fn step3p7_experts_round_weighted_outputs_in_expert_index_order() {
    use onnx_transformers_importer::import_step3p7_experts_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type":"step3p7", "image_token_id":3, "text_config":{
            "model_type":"step3p5", "hidden_size":2, "vocab_size":4, "dtype":"bfloat16",
            "num_hidden_layers":2, "moe_layers_enum":[1], "moe_num_experts":4,
            "moe_top_k":3, "moe_intermediate_size":1, "swiglu_limits":[0,1],
        },
    });
    let enc = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let round = |x| half::bf16::from_f32(x).to_f32();
    let matrices = [
        ("gate", [4, 1, 2], [1., 0., 1., 0., 1., 0., 1., 0.]),
        ("up", [4, 1, 2], [0., 1., 0., 1., 0., 1., 0., 1.]),
        (
            "down",
            [4, 2, 1],
            [256., 4., 1., 0.125, -256., -4., 0.5, -1.],
        ),
    ];
    let tensors: Vec<_> = matrices
        .iter()
        .map(|(stem, shape, value)| SourceTensor {
            name: format!("model.layers.1.moe.{stem}_proj.weight"),
            shape: shape.to_vec(),
            dtype: "BF16",
            bytes: enc(value),
        })
        .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let m = import_step3p7_experts_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        1,
    )
    .unwrap();
    for tensor in tensors {
        let bound = m.weights.named_initializer(&tensor.name).unwrap();
        assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
        assert_eq!(m.weights.bytes(bound.weight()).unwrap(), tensor.bytes);
    }
    let ids = [2, 0, 1, 2, 1, 0];
    let route_weights = [1., 1., 1., 0.5, 1., 0.5];
    m.validate_routes(&ids, &route_weights).unwrap();
    assert!(m.validate_routes(&[2, 2, 1], &[1.; 3]).is_err());
    assert!(m.validate_routes(&[2, 4, 1], &[1.; 3]).is_err());
    let x: [f32; 4] = [2., 3., -2., -3.];
    let mut expected = Vec::new();
    for row in 0..2 {
        let mut out = [0.; 2];
        let gate = (x[2 * row] / (1. + (-x[2 * row]).exp())).min(1.);
        let up = x[2 * row + 1].clamp(-1., 1.);
        for expert in 0..4 {
            let Some(slot) = ids[3 * row..][..3]
                .iter()
                .position(|&id| id == expert as i64)
            else {
                continue;
            };
            for (lane, sum) in out.iter_mut().enumerate() {
                let contrib = round(
                    gate * up * matrices[2].2[2 * expert + lane] * route_weights[3 * row + slot],
                );
                *sum = round(*sum + contrib);
            }
        }
        expected.extend(out);
    }
    assert_eq!(expected[0], 0.);
    let mut m = session(m.graph, m.weights, "none");
    let x = Tensor::from_raw(DataType::BFloat16, vec![1, 2, 2], &enc(&x)).unwrap();
    let ids = Tensor::from_i64(&[1, 2, 3], &ids).unwrap();
    let route_weights = Tensor::from_f32(&[1, 2, 3], &route_weights).unwrap();
    let out = m
        .run(&[
            ("hidden_states", &x),
            ("selected_experts", &ids),
            ("routing_weights", &route_weights),
        ])
        .unwrap();
    assert_eq!(out[0].shape, [1, 2, 2]);
    assert_eq!(out[0].dtype, DataType::BFloat16);
    assert_eq!(out[0].as_bytes(), enc(&expected));
}

#[test]
fn step3p7_router_ranks_with_f32_correction_but_mixes_with_unbiased_scores() {
    use onnx_transformers_importer::import_step3p7_router_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "step3p7", "image_token_id": 3, "text_config": {
            "model_type": "step3p5", "hidden_size": 2, "vocab_size": 4, "dtype": "bfloat16",
            "num_hidden_layers": 2, "moe_layers_enum": [1], "moe_num_experts": 3, "moe_top_k": 2,
            "need_fp32_gate": true, "use_moe_router_bias": true, "moe_router_activation": "sigmoid",
            "moe_router_scaling_factor": 3.0,
        },
    });
    let bf16 = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let tensors = [
        SourceTensor {
            name: "model.layers.1.moe.gate.weight".into(),
            shape: vec![3, 2],
            dtype: "BF16",
            bytes: bf16(&[1., 0., 0., 0., -1., 0.]),
        },
        SourceTensor {
            name: "model.layers.1.moe.router_bias".into(),
            shape: vec![3],
            dtype: "F32",
            bytes: [0f32, 0., 0.61]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        },
    ];
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let import = |layer| {
        import_step3p7_router_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            layer,
        )
    };
    assert!(format!("{:#}", import(0).err().unwrap()).contains("dense"));
    let m = import(1).unwrap();
    for tensor in tensors {
        let bound = m.weights.named_initializer(&tensor.name).unwrap();
        assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
        assert_eq!(m.weights.bytes(bound.weight()).unwrap(), tensor.bytes);
    }
    let input =
        Tensor::from_raw(DataType::BFloat16, vec![1, 2, 2], &bf16(&[1., 2., -1., 1.])).unwrap();
    let mut m = session(m.graph, m.weights, "none");
    let out = m.run(&[("hidden_states", &input)]).unwrap();
    assert_eq!(out[0].shape, [1, 2, 2]);
    assert_eq!(out[0].dtype, DataType::Int64);
    assert_eq!(
        out[0].as_bytes(),
        [2i64, 0, 2, 1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect::<Vec<_>>()
    );
    let p = |x: f32| 1. / (1. + (-x).exp());
    let expected = [[p(-1.), p(1.)], [p(1.), 0.5]]
        .into_iter()
        .flat_map(|[a, b]| [3. * a / (a + b), 3. * b / (a + b)])
        .collect::<Vec<_>>();
    assert_eq!(out[1].dtype, DataType::Float32);
    near(&out[1].to_vec_f32(), &expected, "routing_weights");
}

#[test]
fn step3p7_rounds_offset_rms_before_original_vocabulary_projection() {
    use onnx_transformers_importer::import_step3p7_readout_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let mut cfg = json!({
        "model_type": "step3p7", "image_token_id": 3, "text_config": {
            "model_type": "step3p5", "hidden_size": 2, "vocab_size": 4, "torch_dtype": "bfloat16",
        },
    });
    let encode = |values: &[f32]| {
        values
            .iter()
            .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let narrow = |x| half::bf16::from_f32(x).to_f32();
    let scale = [-0.375, 0.75];
    let weight = [1., 0., 0., 1., 0.625, -0.75, -1., 0.25];
    let source = [
        SourceTensor {
            name: "model.norm.weight".into(),
            shape: vec![2],
            dtype: "BF16",
            bytes: encode(&scale),
        },
        SourceTensor {
            name: HEAD_KEY.into(),
            shape: vec![4, 2],
            dtype: "BF16",
            bytes: encode(&weight),
        },
    ];
    write_checkpoint(root.path(), &cfg, &source, true);
    let import = || {
        import_step3p7_readout_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
    };
    let imported = import().unwrap();
    assert_eq!(imported.dtype, DataType::BFloat16);
    assert_eq!(imported.graph.opset_import(""), Some(29));
    for tensor in source {
        let bound = imported.weights.named_initializer(&tensor.name).unwrap();
        assert!(
            imported
                .weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
        assert_eq!(
            imported.weights.bytes(bound.weight()).unwrap(),
            tensor.bytes
        );
    }
    let rows = [[1.25f32, -0.75], [0., 0.], [-1., 3.]];
    let expected = rows
        .iter()
        .flat_map(|x| {
            let rms = ((x[0] * x[0] + x[1] * x[1]) * 0.5 + 1e-5).sqrt();
            let z = [
                narrow(x[0] / rms * (1. + scale[0])),
                narrow(x[1] / rms * (1. + scale[1])),
            ];
            weight
                .chunks_exact(2)
                .map(move |w| narrow(w[0] * z[0] + w[1] * z[1]))
        })
        .collect::<Vec<_>>();
    let mut session = session(imported.graph, imported.weights, "none");
    let input =
        Tensor::from_raw(DataType::BFloat16, vec![1, 3, 2], &encode(&rows.concat())).unwrap();
    let output = session.run(&[("hidden_states", &input)]).unwrap();
    assert_eq!(output[0].shape, [1, 3, 4]);
    assert_eq!(output[0].dtype, DataType::BFloat16);
    assert_eq!(output[0].as_bytes(), encode(&expected));
    cfg["text_config"]["rms_norm_eps"] = json!(0);
    write_config(root.path(), &cfg);
    assert!(format!("{:#}", import().err().unwrap()).contains("rms_norm_eps"));
}

#[test]
fn step3p7_assembles_projected_image_rows_in_placeholder_order() {
    use onnx_transformers_importer::import_step3p7_embeddings_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let config = json!({
        "model_type": "step3p7", "architectures": ["Step3p7ForConditionalGeneration"],
        "image_token_id": 3, "text_config": {
            "model_type": "step3p5", "hidden_size": 2, "vocab_size": 4, "torch_dtype": "bfloat16",
        },
    });
    let bf16 = |values: &[f32]| {
        values
            .iter()
            .flat_map(|&x| half::bf16::from_f32(x).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let tensors = [
        SourceTensor {
            name: EMBEDDING.into(),
            shape: vec![4, 2],
            dtype: "BF16",
            bytes: bf16(&[0., 1., 2., 3., 4., 5., 6., 7.]),
        },
        SourceTensor {
            name: HEAD_KEY.into(),
            shape: vec![4, 2],
            dtype: "BF16",
            bytes: vec![0; 16],
        },
    ];
    write_checkpoint(root.path(), &config, &tensors, true);
    fs::remove_file(root.path().join(SHARD_B)).unwrap();
    let imported = import_step3p7_embeddings_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        DataType::BFloat16,
    )
    .unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(imported.image_token_id, 3);
    let table = imported.weights.named_initializer(EMBEDDING).unwrap();
    assert!(
        imported
            .weights
            .external_mmap_provenance(table.weight())
            .is_some()
    );
    assert_eq!(
        imported.weights.bytes(table.weight()).unwrap(),
        tensors[0].bytes
    );
    assert!(imported.weights.named_initializer(HEAD_KEY).is_none());
    let mut m = session(imported.graph, imported.weights, "none");
    let ids = Tensor::from_i64(&[1, 4], &[3, 1, 3, 2]).unwrap();
    let features =
        Tensor::from_raw(DataType::BFloat16, vec![2, 2], &bf16(&[-1., -2., -3., -4.])).unwrap();
    let out = m
        .run(&[("input_ids", &ids), ("projected_features", &features)])
        .unwrap();
    assert_eq!(out[0].shape, [1, 4, 2]);
    assert_eq!(out[0].to_vec_f32(), [-1., -2., 2., 3., -3., -4., 4., 5.]);
    let empty = Tensor::from_raw(DataType::BFloat16, vec![0, 2], &[]).unwrap();
    assert!(
        m.run(&[("input_ids", &ids), ("projected_features", &empty)])
            .is_err()
    );
    let ids = Tensor::from_i64(&[1, 1], &[0]).unwrap();
    let out = m
        .run(&[("input_ids", &ids), ("projected_features", &empty)])
        .unwrap();
    assert_eq!(out[0].to_vec_f32(), [0., 1.]);
}

enum PlaceholderDecoder {
    AudioFlamingo,
    Moss,
    FunAsrNano,
    Qianfan,
    Voxtral,
    Ovis25,
}

#[test]
fn ovis25_replaces_negative_visual_markers_and_replays_tied_qwen3_kv() {
    check_media_placeholder_decoder(PlaceholderDecoder::Ovis25);
}

#[test]
fn ovis25_transformers_prompt_and_decoder_replay_original_tied_qwen3() {
    use onnx_transformers_importer::import_ovis25_transformers_text_checkpoint;
    let root = tempfile::tempdir().unwrap();
    let standalone = tempfile::tempdir().unwrap();
    let fixture = oracle::qwen(true, false);
    let mut text = qwen_config(true, false);
    text["tie_word_embeddings"] = json!(true);
    text["dtype"] = json!("bfloat16");
    text.as_object_mut().unwrap().remove("torch_dtype");
    let mut tensors = hf_tensors(&fixture, false, "BF16");
    tensors.retain(|tensor| tensor.name != HEAD_KEY);
    write_checkpoint(standalone.path(), &text, &tensors, false);
    let width = fixture.hidden;
    let embedding = &tensors
        .iter()
        .find(|x| x.name == "model.embed_tokens.weight")
        .unwrap()
        .bytes;
    let row = |id: usize| &embedding[id * width * 2..(id + 1) * width * 2];
    let image = Tensor::from_raw(DataType::BFloat16, vec![1, width], row(3)).unwrap();
    let video = Tensor::from_raw(DataType::BFloat16, vec![1, width], row(4)).unwrap();
    let empty = Tensor::zeros(DataType::BFloat16, vec![0, width]).unwrap();
    let vte = [0, 1, 2, 3, 4, 5, 6, 2]
        .into_iter()
        .flat_map(|id| row(id).iter().copied())
        .collect();
    for tensor in &mut tensors {
        tensor.name = format!("llm.{}", tensor.name);
    }
    tensors.push(SourceTensor {
        name: "vte.weight".into(),
        shape: vec![8, width],
        dtype: "BF16",
        bytes: vte,
    });
    write_checkpoint(
        root.path(),
        &json!({
            "model_type": "ovis2_5", "architectures": ["Ovis2_5ForConditionalGeneration"],
            "text_config": text,
            "vision_config": {"model_type": "ovis2_5_vision", "vocab_size": 8, "num_visual_indicator_tokens": 4},
            "image_token_id": 1, "video_token_id": 2,
            "image_start_token_id": 3, "image_end_token_id": 4,
            "video_start_token_id": 5, "video_end_token_id": 6
        }),
        &tensors,
        true,
    );
    let options = ImportOptions::default();
    let admission = Arc::new(Admission::default());
    let model = import_ovis25_transformers_text_checkpoint(root.path(), admission.clone(), options)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let bound = model
        .embedding_weights
        .named_initializer("vte.weight")
        .unwrap();
    assert!(
        model
            .embedding_weights
            .external_mmap_provenance(bound.weight())
            .is_some()
    );
    assert!(
        model
            .decoder
            .weights
            .named_initializer("vte.weight")
            .is_none()
    );
    assert!(
        model
            .decoder
            .weights
            .named_initializer("llm.model.embed_tokens.weight")
            .is_some()
    );
    assert_eq!(
        model
            .decoder
            .model
            .decoder
            .state_groups
            .iter()
            .map(|group| group.ports.len())
            .sum::<usize>(),
        2 * fixture.head_dims.len()
    );
    let reference = import_checkpoint(standalone.path(), admission, options).unwrap();
    let mut reference = session(reference.model.graph, reference.weights, "none");
    let mut prompt = session(model.embeddings, model.embedding_weights, "none");
    let mut decoder = session(model.decoder.model.graph, model.decoder.weights, "none");
    let mut cache: BTreeMap<_, _> = fixture
        .head_dims
        .iter()
        .enumerate()
        .flat_map(|(layer, &dim)| {
            ["key", "value"].map(|role| {
                (
                    format!("past_key_values.{layer}.{role}"),
                    Tensor::zeros(DataType::Float32, vec![1, fixture.kv_heads, 0, dim]).unwrap(),
                )
            })
        })
        .collect();
    for (ids, expected, start, img, vid) in [
        (
            &[3, 1, 4, 5, 2, 6][..],
            &[4, 3, 5, 6, 4, 2][..],
            0,
            &image,
            &video,
        ),
        (&[0][..], &[0][..], 6, &empty, &empty),
    ] {
        let positions = Tensor::from_i64(
            &[1, ids.len()],
            &(start..start + ids.len() as i64).collect::<Vec<_>>(),
        )
        .unwrap();
        let ids = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
        let expected = Tensor::from_i64(&[1, expected.len()], expected).unwrap();
        let embeds = prompt
            .run(&[
                ("input_ids", &ids),
                ("image_features", img),
                ("video_features", vid),
            ])
            .unwrap();
        let feeds = |first| {
            [first, ("position_ids", &positions)]
                .into_iter()
                .chain(cache.iter().map(|(key, value)| (key.as_str(), value)))
                .collect::<Vec<_>>()
        };
        let actual = decoder.run(&feeds(("inputs_embeds", &embeds[0]))).unwrap();
        let expected = reference.run(&feeds(("input_ids", &expected))).unwrap();
        assert_eq!(actual.len(), expected.len());
        cache.clear();
        for ((port, actual), expected) in decoder.outputs().iter().zip(actual).zip(expected) {
            assert_eq!(actual.shape, expected.shape);
            near(&actual.to_vec_f32(), &expected.to_vec_f32(), &port.name);
            if port.name.starts_with("present.") {
                cache.insert(
                    port.name.replacen("present.", "past_key_values.", 1),
                    actual,
                );
            }
        }
    }
}

#[test]
fn fun_asr_nano_replaces_audio_placeholders_and_replays_tied_qwen3_kv() {
    check_media_placeholder_decoder(PlaceholderDecoder::FunAsrNano);
}

#[test]
fn step3p7_ffn_binds_dense_or_shared_expert_and_clips_after_silu() {
    use onnx_transformers_importer::import_step3p7_feed_forward_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let cfg = json!({
        "model_type": "step3p7", "image_token_id": 3, "text_config": {
            "model_type": "step3p5", "hidden_size": 2, "vocab_size": 4, "dtype": "bfloat16",
            "num_hidden_layers": 2, "intermediate_size": 1, "share_expert_dim": 1,
            "moe_layers_enum": "1", "swiglu_limits_shared": [0, 1],
        },
    });
    let enc = |x: &[f32]| {
        x.iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect::<Vec<_>>()
    };
    let round = |x| half::bf16::from_f32(x).to_f32();
    let tensors: Vec<_> = [(0, "mlp"), (1, "share_expert")]
        .into_iter()
        .flat_map(|(layer, branch)| {
            [
                ("gate", [1, 2], [1., 0.]),
                ("up", [1, 2], [0., 1.]),
                ("down", [2, 1], [0.5, -1.]),
            ]
            .map(|(stem, shape, value)| SourceTensor {
                name: format!("model.layers.{layer}.{branch}.{stem}_proj.weight"),
                shape: shape.to_vec(),
                dtype: "BF16",
                bytes: enc(&value),
            })
        })
        .collect();
    write_checkpoint(root.path(), &cfg, &tensors, true);
    let x: [f32; 8] = [2., 3., 2., -3., -2., 3., 0.5, -0.5];
    let input = Tensor::from_raw(DataType::BFloat16, vec![1, 4, 2], &enc(&x)).unwrap();
    for layer in 0..2 {
        let m = import_step3p7_feed_forward_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            layer,
        )
        .unwrap();
        assert_eq!(m.shared_expert, layer == 1);
        for tensor in &tensors[3 * layer..][..3] {
            let bound = m.weights.named_initializer(&tensor.name).unwrap();
            assert!(m.weights.external_mmap_provenance(bound.weight()).is_some());
            assert_eq!(m.weights.bytes(bound.weight()).unwrap(), tensor.bytes);
        }
        let expected: Vec<_> = x
            .chunks_exact(2)
            .flat_map(|v| {
                let gate = round(v[0] / (1. + (-v[0]).exp()));
                let (gate, up) = if layer == 1 {
                    (gate.min(1.), v[1].clamp(-1., 1.))
                } else {
                    (gate, v[1])
                };
                let product = round(gate * up);
                [round(0.5 * product), -product]
            })
            .collect();
        let mut m = session(m.graph, m.weights, "none");
        let out = m.run(&[("hidden_states", &input)]).unwrap();
        assert_eq!(out[0].shape, [1, 4, 2]);
        assert_eq!(out[0].as_bytes(), enc(&expected));
    }
}

fn check_media_placeholder_decoder(kind: PlaceholderDecoder) {
    use onnx_transformers_importer::{
        import_audioflamingo3_text_checkpoint, import_fun_asr_nano_text_checkpoint,
        import_moss_transcribe_diarize_text_checkpoint, import_ovis25_text_checkpoint,
        import_qianfan_ocr_text_checkpoint, import_voxtral_text_checkpoint,
    };

    let moss = matches!(kind, PlaceholderDecoder::Moss);
    let fun = matches!(kind, PlaceholderDecoder::FunAsrNano);
    let ovis = matches!(kind, PlaceholderDecoder::Ovis25);
    let tied = moss || fun || ovis;
    let qianfan = matches!(kind, PlaceholderDecoder::Qianfan);
    let voxtral = matches!(kind, PlaceholderDecoder::Voxtral);
    let root = tempfile::tempdir().unwrap();
    let standalone = tempfile::tempdir().unwrap();
    let fixture = if voxtral {
        fixture()
    } else {
        oracle::qwen(tied || qianfan, false)
    };
    let mut text = if voxtral {
        config()
    } else {
        qwen_config(tied || qianfan, false)
    };
    text["tie_word_embeddings"] = json!(tied);
    text["dtype"] = json!("bfloat16");
    text.as_object_mut().unwrap().remove("torch_dtype");
    let mut tensors = hf_tensors(&fixture, false, "BF16");
    if tied {
        tensors.retain(|tensor| tensor.name != HEAD_KEY);
    }
    write_checkpoint(standalone.path(), &text, &tensors, false);
    let embedding = tensors
        .iter()
        .find(|x| x.name == "model.embed_tokens.weight")
        .unwrap();
    let width = fixture.hidden;
    let audio = embedding.bytes[3 * width * 2..4 * width * 2].to_vec();
    let visual: Vec<_> = [3, 4, 5, 6, 2]
        .into_iter()
        .flat_map(|id| {
            embedding.bytes[id * width * 2..(id + 1) * width * 2]
                .iter()
                .copied()
        })
        .collect();
    for tensor in &mut tensors {
        tensor.name = if ovis {
            format!("llm.{}", tensor.name)
        } else if tied {
            format!(
                "model.language_model.{}",
                tensor.name.strip_prefix("model.").unwrap()
            )
        } else {
            format!("language_model.{}", tensor.name)
        };
    }
    text.as_object_mut().unwrap().remove("dtype");
    if qianfan {
        text["ep_size"] = json!(1);
        text["micro_forward"] = json!(false);
    } else if !tied && !voxtral {
        text["model_max_length"] = json!(CONTEXT);
    }
    let cfg = if ovis {
        text["torch_dtype"] = json!("float32");
        text["_attn_implementation_autoset"] = json!(true);
        json!({"model_type":"ovis2_5","architectures":["Ovis2_5"],
            "torch_dtype":"bfloat16", "llm_config":text, "hidden_size":width,
            "vit_config":{"model_type":"siglip2_navit","hidden_size":4,
                "num_channels":3,"patch_size":2,"num_patches":-1}})
    } else if voxtral {
        json!({"model_type":"voxtral","architectures":["VoxtralForConditionalGeneration"],
            "torch_dtype":"bfloat16", "text_config":text, "audio_token_id":2})
    } else if qianfan {
        json!({
            "model_type": "qianfan_ocr", "architectures": ["QianfanOCRForConditionalGeneration"],
            "torch_dtype": "bfloat16", "text_config": text, "image_token_id": 2,
        })
    } else if fun {
        json!({
            "model_type": "fun_asr_nano", "architectures": ["FunAsrNanoForConditionalGeneration"],
            "dtype": "bfloat16", "text_config": text, "audio_token_id": 2, "tie_word_embeddings": true,
        })
    } else {
        json!({
            "model_type": if moss { "moss_transcribe_diarize" } else { "audioflamingo3" },
            "dtype": if moss { "bfloat16" } else { "float32" },
            "architectures": [if moss { "MossTranscribeDiarizeForConditionalGeneration" } else { "AudioFlamingo3ForConditionalGeneration" }],
            "audio_config": {"model_type": if moss { "moss_transcribe_diarize_audio" } else { "audioflamingo3_encoder" }},
            "text_config": text, "audio_token_id": 2,
        })
    };
    let windows = write_checkpoint(root.path(), &cfg, &tensors, true);
    let (graph, embedding_weights, imported, token) = if ovis {
        let m = import_ovis25_text_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(m.visual_markers, [-300, -301, -302, -303, -304]);
        for t in &tensors {
            let bound = m.decoder.weights.named_initializer(&t.name).unwrap();
            let WeightRef::External { path, offset, .. } = bound.weight() else {
                panic!("expected external Ovis tensor {}", t.name);
            };
            assert_eq!((path, *offset), (&windows[&t.name].0, windows[&t.name].1));
            assert_eq!(m.decoder.weights.bytes(bound.weight()).unwrap(), t.bytes);
        }
        (
            m.embeddings,
            m.embedding_weights,
            m.decoder,
            m.visual_markers[0],
        )
    } else if voxtral {
        let m = import_voxtral_text_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            DataType::BFloat16,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let head = m
            .decoder
            .weights
            .named_initializer("language_model.lm_head.weight")
            .unwrap();
        assert!(
            m.decoder
                .weights
                .external_mmap_provenance(head.weight())
                .is_some()
        );
        (
            m.embeddings,
            m.embedding_weights,
            m.decoder,
            m.audio_token_id,
        )
    } else if qianfan {
        let head = "language_model.lm_head.weight";
        let index = root.path().join(INDEX);
        let mut stale: Value = serde_json::from_slice(&fs::read(&index).unwrap()).unwrap();
        stale["weight_map"][head] = json!(if stale["weight_map"][head] == SHARD_A {
            SHARD_B
        } else {
            SHARD_A
        });
        fs::write(index, serde_json::to_vec(&stale).unwrap()).unwrap();
        let m = import_qianfan_ocr_text_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            DataType::BFloat16,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        let bound = m.decoder.weights.named_initializer(head).unwrap();
        let WeightRef::External { path, offset, .. } = bound.weight() else {
            panic!("expected external head")
        };
        assert_eq!((path, *offset), (&windows[head].0, windows[head].1));
        (
            m.embeddings,
            m.embedding_weights,
            m.decoder,
            m.image_token_id,
        )
    } else if fun {
        let m = import_fun_asr_nano_text_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            DataType::BFloat16,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        for t in &tensors {
            let bound = m.decoder.weights.named_initializer(&t.name).unwrap();
            let WeightRef::External { path, offset, .. } = bound.weight() else {
                panic!("expected external Fun-ASR tensor {}", t.name);
            };
            assert_eq!((path, *offset), (&windows[&t.name].0, windows[&t.name].1));
            assert_eq!(m.decoder.weights.bytes(bound.weight()).unwrap(), t.bytes);
        }
        (
            m.embeddings,
            m.embedding_weights,
            m.decoder,
            m.audio_token_id,
        )
    } else if moss {
        let m = import_moss_transcribe_diarize_text_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            DataType::BFloat16,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        (
            m.embeddings,
            m.embedding_weights,
            m.decoder,
            m.audio_token_id,
        )
    } else {
        let m = import_audioflamingo3_text_checkpoint(
            root.path(),
            Arc::new(Admission::default()),
            ImportOptions::default(),
            DataType::BFloat16,
        )
        .unwrap_or_else(|e| panic!("{e:#}"));
        (
            m.embeddings,
            m.embedding_weights,
            m.decoder,
            m.audio_token_id,
        )
    };
    assert_eq!(token, if ovis { -300 } else { 2 });
    assert_eq!(
        imported
            .model
            .decoder
            .state_groups
            .iter()
            .map(|group| group.ports.len())
            .sum::<usize>(),
        2 * fixture.head_dims.len()
    );
    let key = if ovis {
        "llm.model.embed_tokens.weight"
    } else if tied {
        "model.language_model.embed_tokens.weight"
    } else {
        "language_model.model.embed_tokens.weight"
    };
    let bound = embedding_weights.named_initializer(key).unwrap();
    assert_eq!(bound.weight().dtype(), DataType::BFloat16);
    assert!(
        embedding_weights
            .external_mmap_provenance(bound.weight())
            .is_some()
    );
    if tied {
        assert!(
            imported.weights.named_initializer(key).is_some(),
            "tied output must share the source embedding"
        );
    }
    let mut embed = session(graph, embedding_weights, "none");
    let mut decoder = session(imported.model.graph, imported.weights, "none");
    let expected = import_checkpoint(
        standalone.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
    )
    .unwrap();
    let mut expected = session(expected.model.graph, expected.weights, "none");
    let mut cache: BTreeMap<_, _> = fixture
        .head_dims
        .iter()
        .enumerate()
        .flat_map(|(layer, &dim)| {
            ["key", "value"].map(|role| {
                (
                    format!("past_key_values.{layer}.{role}"),
                    Tensor::zeros(DataType::Float32, vec![1, fixture.kv_heads, 0, dim]).unwrap(),
                )
            })
        })
        .collect();
    let (n, data) = if ovis { (5, &visual) } else { (1, &audio) };
    let source = Tensor::from_raw(DataType::BFloat16, vec![n, width], data).unwrap();
    let empty = Tensor::from_raw(DataType::BFloat16, vec![0, width], &[]).unwrap();
    let steps = if ovis {
        [
            (
                &[1, -304, -300, -301, -302, -303, -999][..],
                &[1, 3, 4, 5, 6, 2, 0][..],
                &[0, 1, 2, 3, 4, 5, 6][..],
                &source,
            ),
            (&[4][..], &[4][..], &[7][..], &empty),
        ]
    } else {
        [
            (&[1, 2][..], &[1, 3][..], &[0, 1][..], &source),
            (&[4][..], &[4][..], &[2][..], &empty),
        ]
    };
    for (ids, reference, pos, audio) in steps {
        let ids = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
        let reference = Tensor::from_i64(&[1, reference.len()], reference).unwrap();
        let positions = Tensor::from_i64(&[1, pos.len()], pos).unwrap();
        let embeddings = embed
            .run(&[("input_ids", &ids), ("projected_features", audio)])
            .unwrap()
            .remove(0);
        let actual_inputs: Vec<_> = [("inputs_embeds", &embeddings), ("position_ids", &positions)]
            .into_iter()
            .chain(cache.iter().map(|(key, value)| (key.as_str(), value)))
            .collect();
        let wanted_inputs: Vec<_> = [("input_ids", &reference), ("position_ids", &positions)]
            .into_iter()
            .chain(cache.iter().map(|(key, value)| (key.as_str(), value)))
            .collect();
        let out = decoder.run(&actual_inputs).unwrap();
        let wanted = expected.run(&wanted_inputs).unwrap();
        assert_eq!(out.len(), wanted.len());
        cache.clear();
        for ((port, actual), want) in decoder.outputs().iter().zip(out).zip(wanted) {
            assert_eq!(actual.shape, want.shape, "{}", port.name);
            near(&actual.to_vec_f32(), &want.to_vec_f32(), &port.name);
            if port.name.starts_with("present.") {
                cache.insert(
                    port.name.replacen("present.", "past_key_values.", 1),
                    actual,
                );
            }
        }
    }
    let placeholder = Tensor::from_i64(&[1, 1], &[token]).unwrap();
    assert!(
        embed
            .run(&[("input_ids", &placeholder), ("projected_features", &empty)])
            .is_err()
    );
}

#[test]
fn qwen3_normalizes_each_head_before_rotary_with_explicit_bias_policy() {
    check_qwen(true, false);
    check_qwen(true, true);
}

#[test]
fn qwen_rejects_mismatched_checkpoint_semantics() {
    let root = tempfile::tempdir().unwrap();
    let single = root.path().join(SINGLE);
    let q_bias = "model.layers.0.self_attn.q_proj.bias";
    let q_norm = "model.layers.0.self_attn.q_norm.weight";
    for (qwen3, missing) in [(false, q_bias), (true, q_norm)] {
        let tensors = hf_tensors(&oracle::qwen(qwen3, false), false, "F32");
        let config = qwen_config(qwen3, false);
        write_checkpoint(root.path(), &config, &tensors, false);
        let mut windowed = config.clone();
        windowed["use_sliding_window"] = json!(true);
        windowed.as_object_mut().unwrap().remove("layer_types");
        write_config(root.path(), &windowed);
        reject(root.path(), "requires explicit layer_types");
        let mut mixed = config.clone();
        mixed["layer_types"] = json!(["full_attention", "sliding_attention"]);
        write_config(root.path(), &mixed);
        reject(root.path(), "layer_types");
        let mut wrong_class = config.clone();
        wrong_class["architectures"] = json!(["LlamaForCausalLM"]);
        write_config(root.path(), &wrong_class);
        reject(root.path(), "architectures");
        if qwen3 {
            let mut implicit_width = config.clone();
            implicit_width.as_object_mut().unwrap().remove("head_dim");
            write_config(root.path(), &implicit_width);
            reject(root.path(), "head_dim is required");
        }
        write_config(root.path(), &config);
        let partial: Vec<_> = tensors.iter().filter(|t| t.name != missing).collect();
        write_shard(&single, &partial);
        reject(root.path(), missing);
    }
    for model_type in ["qwen2", "qwen3"] {
        let error = ArchitectureResolvers::default()
            .register(model_type, std::num::NonZeroU32::MIN, |_, _| unreachable!())
            .unwrap_err();
        assert!(error.to_string().contains("non-built-in"));
    }
}

#[test]
fn mistral_and_qwen_local_attention_match_across_the_window_boundary() {
    let mistral_config = |width: Value| {
        let mut config = config();
        config["model_type"] = json!("mistral");
        config["architectures"] = json!(["MistralForCausalLM"]);
        config["sliding_window"] = width;
        config
    };
    let qwen_local_config = |qwen3| {
        let mut config = qwen_config(qwen3, false);
        config["use_sliding_window"] = json!(true);
        config["sliding_window"] = json!(2);
        config["layer_types"] = json!(["full_attention", "sliding_attention"]);
        config
    };
    for (config, mut fixture, schedule) in [
        (mistral_config(json!(2)), fixture(), [Some(2); LAYERS]),
        (mistral_config(Value::Null), fixture(), [None; LAYERS]),
        (
            qwen_local_config(false),
            oracle::qwen(false, false),
            [None, Some(2)],
        ),
        (
            qwen_local_config(true),
            oracle::qwen(true, false),
            [None, Some(2)],
        ),
    ] {
        fixture.rotary_split_half = true;
        if schedule.iter().any(Option::is_some) {
            let ids = [1, 3, 2, 5, 4];
            let positions = [0, 2, 5, 8, 11];
            let full = fixture.reference_positions(&ids, &positions, 1., 1);
            fixture.layer_windows = Some(schedule.to_vec());
            let windowed = fixture.reference_positions(&ids, &positions, 1., 1);
            assert!(
                full["logits"]
                    .iter()
                    .zip(&windowed["logits"])
                    .any(|(a, b)| (a - b).abs() > 0.001),
                "fixture must detect ignoring the sliding window: {}",
                config["model_type"],
            );
        }
        let root = tempfile::tempdir().unwrap();
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &config, &tensors, false);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(&imported, &tensors, &windows, &admission, 1, false);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
    }
}

#[test]
fn rejects_invalid_or_ambiguous_window_profiles() {
    let root = tempfile::tempdir().unwrap();
    let mut mistral = config();
    mistral["model_type"] = json!("mistral");
    mistral["architectures"] = json!(["MistralForCausalLM"]);
    write_config(root.path(), &mistral);
    reject(root.path(), "sliding_window is missing");
    mistral["sliding_window"] = json!(0);
    write_config(root.path(), &mistral);
    reject(root.path(), "sliding_window=0");

    let mut qwen = qwen_config(true, false);
    qwen["use_sliding_window"] = json!(true);
    qwen["layer_types"] = json!(["full_attention", "sliding_attention"]);
    write_config(root.path(), &qwen);
    reject(root.path(), "requires sliding_window");
    qwen["layer_types"] = json!(["sliding_attention"]);
    write_config(root.path(), &qwen);
    reject(root.path(), "one attention type per layer");
    qwen["layer_types"] = json!(["full_attention", "unknown_attention"]);
    write_config(root.path(), &qwen);
    reject(root.path(), "layer_types[1]");
}

#[test]
fn granite_preserves_declared_gains_and_projection_biases() {
    for bias in [false, true] {
        let mut config = config();
        config["model_type"] = json!("granite");
        config["architectures"] = json!(["GraniteForCausalLM"]);
        let mut fixture = oracle::granite(bias);
        fixture.attention_scale = Some(1.);
        if bias {
            config["attention_bias"] = json!(true);
            config["mlp_bias"] = json!(true);
            config["embedding_multiplier"] = json!(2.5);
            config["attention_multiplier"] = json!(0.21);
            config["residual_multiplier"] = json!(0.35);
            config["logits_scaling"] = json!(4.0);
            fixture.embedding_gain = 2.5;
            fixture.attention_scale = Some(0.21);
            fixture.residual_gain = 0.35;
            fixture.logits_gain = 0.25;
        }
        let root = tempfile::tempdir().unwrap();
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &config, &tensors, bias);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if bias { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        if bias {
            let bias_key = "model.layers.0.mlp.down_proj.bias";
            let partial: Vec<_> = tensors.iter().filter(|t| t.name != bias_key).collect();
            let indices = root.path().join(INDEX);
            drop(imported.weights);
            fs::remove_file(indices).unwrap();
            write_shard(&root.path().join(SINGLE), &partial);
            reject(root.path(), bias_key);
        }
    }
}

#[test]
fn rejects_invalid_or_misplaced_granite_scaling() {
    let root = tempfile::tempdir().unwrap();
    let mut invalid = config();
    invalid["attention_multiplier"] = json!(0.25);
    write_config(root.path(), &invalid);
    reject(root.path(), "without Granite scaling fields");
    invalid["model_type"] = json!("granite");
    invalid["architectures"] = json!(["GraniteForCausalLM"]);
    for divisor in [0., 1e-40] {
        invalid["logits_scaling"] = json!(divisor);
        write_config(root.path(), &invalid);
        reject(root.path(), "finite Float32 reciprocal");
    }
}

#[test]
fn mixtral_grouped_expert_weights_match_scalar_top_k_routing() {
    let root = tempfile::tempdir().unwrap();
    let fixture = oracle::mixtral();
    let tensors = hf_tensors(&fixture, false, "F32");
    let windows = write_checkpoint(root.path(), &mixtral_config(), &tensors, true);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(&imported, &tensors, &windows, &admission, 2, false);
    let graph = imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(
        graph
            .nodes()
            .iter()
            .all(|(_, node)| node.is_default_domain())
    );
    assert_eq!(
        graph
            .nodes()
            .iter()
            .filter(|(_, node)| node.op_type == "TopK")
            .count(),
        LAYERS,
    );
    for optimization in ["none", "all"] {
        check_trace(
            graph.clone(),
            imported.weights.clone(),
            optimization,
            &fixture,
            false,
        );
    }
}

#[test]
fn mixtral_rejects_bad_routing_geometry_and_mixed_weight_layout() {
    let root = tempfile::tempdir().unwrap();
    let config = mixtral_config();
    let mut invalid = config.clone();
    invalid["num_experts_per_tok"] = json!(4);
    write_config(root.path(), &invalid);
    reject(root.path(), "num_experts_per_tok=4");
    invalid = config.clone();
    invalid["output_router_logits"] = json!(true);
    write_config(root.path(), &invalid);
    reject(root.path(), "output_router_logits=true");

    let mut tensors = hf_tensors(&oracle::mixtral(), false, "F32");
    let router = tensors
        .iter_mut()
        .find(|tensor| tensor.name == "model.layers.0.mlp.gate.weight")
        .unwrap();
    router.name = "model.layers.0.block_sparse_moe.gate.weight".into();
    write_checkpoint(root.path(), &config, &tensors, false);
    reject(root.path(), "mixes grouped and split expert weights");
}

#[test]
fn olmo2_normalizes_full_qk_projections_and_both_residual_branches() {
    let root = tempfile::tempdir().unwrap();
    let fixture = oracle::olmo2();
    let mut config = config();
    config["model_type"] = json!("olmo2");
    config["architectures"] = json!(["Olmo2ForCausalLM"]);
    config["head_dim"] = json!(HEAD);
    config["num_attention_heads"] = json!(4);
    config["num_key_value_heads"] = json!(fixture.kv_heads);
    let tensors = hf_tensors(&fixture, false, "F32");
    let windows = write_checkpoint(root.path(), &config, &tensors, false);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(&imported, &tensors, &windows, &admission, 1, false);
    let graph = imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(
        graph
            .nodes()
            .iter()
            .all(|(_, node)| node.is_default_domain())
    );
    let mut wrong = fixture.clone();
    wrong.full_qk_per_head_control = true;
    let ids = [1, 3, 2, 5, 4];
    let expected = fixture.reference(&ids, 1., 1);
    let wrong = wrong.reference(&ids, 1., 1);
    assert!(
        expected["present.0.key"]
            .iter()
            .zip(&wrong["present.0.key"])
            .any(|(a, b)| (a - b).abs() > 0.001),
        "the fixture must detect head-local normalization in place of full projection RMSNorm",
    );
    for optimization in ["none", "all"] {
        check_trace(
            graph.clone(),
            imported.weights.clone(),
            optimization,
            &fixture,
            false,
        );
    }
    drop(imported.weights);
    for key in [
        "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.post_feedforward_layernorm.weight",
    ] {
        let partial: Vec<_> = tensors.iter().filter(|tensor| tensor.name != key).collect();
        write_shard(&root.path().join(SINGLE), &partial);
        reject(root.path(), key);
    }
}

#[test]
fn original_olmo_preserves_weightless_layer_norm_and_pre_rotary_clipping() {
    let root = tempfile::tempdir().unwrap();
    let mut config = config();
    config["model_type"] = json!("olmo");
    config["architectures"] = json!(["OlmoForCausalLM"]);
    config["clip_qkv"] = json!(0.22);
    config["tie_word_embeddings"] = json!(true);
    config.as_object_mut().unwrap().remove("rms_norm_eps");

    let mut fixture = fixture();
    fixture.rotary_split_half = true;
    fixture.layer_norm = true;
    fixture.non_affine_norm = true;
    fixture.qkv_clip = Some(0.22);
    fixture
        .wire
        .retain(|(name, ..)| !name.contains("norm") && name != "output.weight");
    fixture
        .weights
        .retain(|name, _| !name.contains("norm") && name != "output.weight");
    let tensors = hf_tensors(&fixture, false, "F32");
    let windows = write_checkpoint(root.path(), &config, &tensors, false);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(&imported, &tensors, &windows, &admission, 1, true);
    let graph = imported.model.graph;
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(
        graph
            .nodes()
            .iter()
            .all(|(_, node)| node.is_default_domain())
    );
    assert!(
        imported
            .weights
            .named_initializer("model.norm.weight")
            .is_none()
    );
    let mut wrong = fixture.clone();
    wrong.qkv_clip_after_rotary_control = true;
    let ids = [1, 3, 2, 5, 4];
    let expected = fixture.reference(&ids, 1., 1);
    let wrong = wrong.reference(&ids, 1., 1);
    assert!(
        expected["present.0.key"]
            .iter()
            .zip(&wrong["present.0.key"])
            .any(|(a, b)| (a - b).abs() > 0.001),
        "the fixture must detect clipping after RoPE",
    );
    for optimization in ["none", "all"] {
        check_trace(
            graph.clone(),
            imported.weights.clone(),
            optimization,
            &fixture,
            false,
        );
    }
    let mut invalid = config.clone();
    invalid["clip_qkv"] = json!(-0.2);
    write_config(root.path(), &invalid);
    reject(root.path(), "finite, nonnegative bound");
    invalid = config;
    invalid["rms_norm_eps"] = json!(1e-5);
    write_config(root.path(), &invalid);
    reject(root.path(), "uses non-affine LayerNorm");
}

#[test]
fn qwen3_moe_preserves_mixed_routing_schedule_and_optional_renormalization() {
    for (layer, renormalize) in [(0, true), (1, false)] {
        let root = tempfile::tempdir().unwrap();
        let fixture =
            oracle::grouped_experts(oracle::qwen(true, false), &[layer], HIDDEN, renormalize);
        let mut config = qwen_config(true, false);
        config["model_type"] = json!("qwen3_moe");
        config["architectures"] = json!(["Qwen3MoeForCausalLM"]);
        config.as_object_mut().unwrap().remove("layer_types");
        config["num_experts"] = json!(3);
        config["num_experts_per_tok"] = json!(2);
        config["moe_intermediate_size"] = json!(HIDDEN);
        config["norm_topk_prob"] = json!(renormalize);
        if layer == 0 {
            config["mlp_only_layers"] = json!([1]);
        } else {
            config["decoder_sparse_step"] = json!(2);
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &config, &tensors, true);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(&imported, &tensors, &windows, &admission, 2, false);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| node.op_type == "TopK")
                .count(),
            1,
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        let mut invalid = config.clone();
        invalid["decoder_sparse_step"] = json!(0);
        write_config(root.path(), &invalid);
        reject(root.path(), "decoder_sparse_step=0");
        invalid = config;
        invalid["mlp_only_layers"] = json!([2]);
        write_config(root.path(), &invalid);
        reject(root.path(), "invalid or repeated layer 2");
    }
}

#[test]
fn stablelm_matches_partial_rope_and_affine_sequential_and_parallel_residuals() {
    for parallel in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::Fixture::stablelm(parallel, false);
        fixture.rotary_width = Some(if parallel { 4 } else { 2 });
        let mut config = config();
        config["model_type"] = json!("stablelm");
        config["architectures"] = json!(["StableLmForCausalLM"]);
        config["hidden_size"] = json!(fixture.hidden);
        config["intermediate_size"] = json!(2 * fixture.hidden);
        config["use_qkv_bias"] = json!(true);
        config["use_parallel_residual"] = json!(parallel);
        config["layer_norm_eps"] = json!(1e-5);
        config.as_object_mut().unwrap().remove("rms_norm_eps");
        if parallel {
            config["rope_parameters"] = json!({
                "rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": 0.5
            });
        }
        let dtype = if parallel {
            "F32"
        } else {
            config["torch_dtype"] = json!("float16");
            for value in fixture.weights.values_mut().flatten() {
                *value = half::f16::from_f32(*value).to_f32();
            }
            "F16"
        };
        let tensors = hf_tensors(&fixture, false, dtype);
        let windows = write_checkpoint(root.path(), &config, &tensors, parallel);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if parallel { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        let mut unsupported = config.clone();
        unsupported["qk_layernorm"] = json!(true);
        write_config(root.path(), &unsupported);
        reject(root.path(), "individual per-head");
        if !parallel {
            let mut invalid = config;
            invalid["partial_rotary_factor"] = json!(0.375);
            write_config(root.path(), &invalid);
            reject(root.path(), "give rotary width 3");
            let partial: Vec<_> = tensors
                .iter()
                .filter(|tensor| tensor.name != "model.norm.bias")
                .collect();
            invalid
                .as_object_mut()
                .unwrap()
                .remove("partial_rotary_factor");
            drop(imported.weights);
            write_config(root.path(), &invalid);
            write_shard(&root.path().join(SINGLE), &partial);
            reject(root.path(), "model.norm.bias");
        }
    }
}

fn llama3_reference_divisors() -> Vec<f32> {
    let (context, stretch, low, high) = (256., 8., 1., 4.);
    let wavelengths = (0..HEAD / 2)
        .map(|pair| std::f32::consts::TAU * 10000f32.powf(2. * pair as f32 / HEAD as f32))
        .collect::<Vec<_>>();
    wavelengths
        .into_iter()
        .map(|wavelength| {
            if wavelength < context / high {
                1.
            } else if wavelength > context / low {
                stretch
            } else {
                let unchanged = (context / wavelength - low) / (high - low);
                (unchanged + (1. - unchanged) / stretch).recip()
            }
        })
        .collect::<Vec<_>>()
}

fn llama3_scaling() -> Value {
    json!({
        "rope_type": "llama3", "factor": 8., "low_freq_factor": 1.,
        "high_freq_factor": 4., "original_max_position_embeddings": 256
    })
}

#[test]
fn llama3_rotary_scales_low_and_middle_bands_in_both_source_schemas() {
    let mut fixture = fixture();
    fixture.rotary_split_half = true;
    let divisors = llama3_reference_divisors();
    assert_eq!((divisors[0], divisors[2]), (1., 8.));
    assert!((1. ..8.).contains(&divisors[1]));
    fixture.rotary_frequency_factors = Some(divisors);
    let tensors = hf_tensors(&fixture, false, "F32");
    for field in ["rope_scaling", "rope_parameters"] {
        let root = tempfile::tempdir().unwrap();
        let mut cfg = config();
        cfg["max_position_embeddings"] = json!(1024);
        cfg[field] = llama3_scaling();
        if field == "rope_parameters" {
            cfg.as_object_mut().unwrap().remove("rope_theta");
            cfg[field]["rope_theta"] = json!(10000.);
        }
        let windows = write_checkpoint(root.path(), &cfg, &tensors, false);
        let admission = Arc::new(Admission::default());
        let imported = import_checkpoint(
            root.path(),
            admission.clone(),
            ImportOptions {
                context_limit: std::num::NonZeroUsize::new(16),
                ..ImportOptions::default()
            },
        )
        .unwrap_or_else(|error| panic!("{error:#}"));
        assert_original(&imported, &tensors, &windows, &admission, 1, false);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        cfg[field]["high_freq_factor"] = json!(0.5);
        write_config(root.path(), &cfg);
        reject(root.path(), "0 < low < high");
    }
}

#[test]
fn exaone4_keeps_rotary_on_sliding_layers_and_nope_on_hybrid_global_layers() {
    for hybrid in [false, true] {
        let fixture = oracle::exaone4(hybrid);
        let root = tempfile::tempdir().unwrap();
        let mut config = config();
        config["model_type"] = json!("exaone4");
        config["architectures"] = json!(["Exaone4ForCausalLM"]);
        config["max_position_embeddings"] = json!(1024);
        config["num_attention_heads"] = json!(3);
        config["head_dim"] = json!(HEAD);
        config["rope_scaling"] = llama3_scaling();
        if hybrid {
            config["sliding_window"] = json!(2);
            config["sliding_window_pattern"] = json!("LG");
            config["layer_types"] = json!(["sliding_attention", "full_attention"]);
        } else {
            config["sliding_window"] = Value::Null;
            config["sliding_window_pattern"] = Value::Null;
            config["layer_types"] = json!(["full_attention", "full_attention"]);
        }

        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &config, &tensors, false);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(&imported, &tensors, &windows, &admission, 1, false);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| node.op_type == "RotaryEmbedding")
                .count(),
            if hybrid { 2 } else { 4 },
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        if hybrid {
            config.as_object_mut().unwrap().remove("layer_types");
            write_config(root.path(), &config);
            reject(root.path(), "requires explicit layer_types");
        }
    }
}

#[test]
fn exaone45_replaces_image_and_video_rows_and_replays_main_decoder_cache() {
    use onnx_transformers_importer::import_exaone45_text_checkpoint;

    let root = tempfile::tempdir().unwrap();
    let standalone = tempfile::tempdir().unwrap();
    let fixture = oracle::exaone4(true);
    let width = fixture.hidden;
    let mut text = config();
    text["model_type"] = json!("exaone4");
    text["architectures"] = json!(["Exaone4ForCausalLM"]);
    text["max_position_embeddings"] = json!(1024);
    text["num_attention_heads"] = json!(3);
    text["head_dim"] = json!(HEAD);
    text["rope_scaling"] = llama3_scaling();
    text["sliding_window"] = json!(2);
    text["sliding_window_pattern"] = json!("LG");
    text["layer_types"] = json!(["sliding_attention", "full_attention"]);
    text.as_object_mut().unwrap().remove("torch_dtype");
    text["dtype"] = json!("bfloat16");
    let mut tensors = hf_tensors(&fixture, false, "BF16");
    write_checkpoint(standalone.path(), &text, &tensors, false);
    let embedding = tensors
        .iter()
        .find(|x| x.name == "model.embed_tokens.weight")
        .unwrap();
    let features = |id: usize| {
        Tensor::from_raw(
            DataType::BFloat16,
            vec![1, width],
            &embedding.bytes[id * width * 2..(id + 1) * width * 2],
        )
        .unwrap()
    };
    let image = features(3);
    let video = features(4);
    let empty = Tensor::from_raw(DataType::BFloat16, vec![0, width], &[]).unwrap();
    for tensor in &mut tensors {
        if let Some(key) = tensor.name.strip_prefix("model.") {
            tensor.name = format!("model.language_model.{key}");
        }
    }
    tensors.push(SourceTensor {
        name: "mtp.fc.weight".into(),
        dtype: "BF16",
        shape: vec![1],
        bytes: vec![0; 2],
    });
    text["model_type"] = json!("exaone4_5_text");
    text["_num_mtp_layers"] = json!(1);
    text["num_nextn_predict_layers"] = json!(1);
    text["mtp_share_layers"] = json!(true);
    text["mtp_loss_scaling_factor"] = json!(0.05);
    let parent = json!({
        "model_type": "exaone4_5", "architectures": ["Exaone4_5_ForConditionalGeneration"],
        "vision_config": {"model_type": "exaone4_5_vision", "hidden_size": 8, "out_hidden_size": width, "spatial_merge_size": 2},
        "text_config": text, "image_token_id": 1, "video_token_id": 2,
    });
    write_checkpoint(root.path(), &parent, &tensors, true);
    let imported = import_exaone45_text_checkpoint(
        root.path(),
        Arc::new(Admission::default()),
        ImportOptions::default(),
        DataType::BFloat16,
    )
    .unwrap_or_else(|err| panic!("{err:#}"));
    assert_eq!([imported.image_token_id, imported.video_token_id], [1, 2]);
    let decoder = imported.decoder;
    assert_eq!(
        decoder
            .model
            .decoder
            .state_groups
            .iter()
            .map(|g| g.ports.len())
            .sum::<usize>(),
        2 * fixture.head_dims.len()
    );
    let head = decoder.weights.named_initializer(HEAD_KEY).unwrap();
    assert_eq!(head.weight().dtype(), DataType::BFloat16);
    assert!(
        decoder
            .weights
            .external_mmap_provenance(head.weight())
            .is_some()
    );
    assert!(decoder.weights.named_initializer("mtp.fc.weight").is_none());
    let mut embed = session(imported.embeddings, imported.embedding_weights, "none");
    let mut actual = session(decoder.model.graph, decoder.weights, "none");
    let reference = import(standalone.path(), Arc::new(Admission::default()));
    let mut reference = session(reference.model.graph, reference.weights, "none");
    let mut cache: BTreeMap<_, _> = fixture
        .head_dims
        .iter()
        .enumerate()
        .flat_map(|(layer, &dim)| {
            ["key", "value"].map(|role| {
                (
                    format!("past_key_values.{layer}.{role}"),
                    Tensor::zeros(DataType::Float32, vec![1, fixture.kv_heads, 0, dim]).unwrap(),
                )
            })
        })
        .collect();
    for (ids, wanted, pos, image, video) in [
        (
            &[2, 0, 1][..],
            &[4, 0, 3][..],
            &[0, 1, 2][..],
            &image,
            &video,
        ),
        (&[4][..], &[4][..], &[3][..], &empty, &empty),
    ] {
        let ids = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
        let wanted = Tensor::from_i64(&[1, wanted.len()], wanted).unwrap();
        let pos = Tensor::from_i64(&[1, pos.len()], pos).unwrap();
        let rows = embed
            .run(&[
                ("input_ids", &ids),
                ("image_features", image),
                ("video_features", video),
            ])
            .unwrap()
            .remove(0);
        let cache_inputs = cache.iter().map(|(key, value)| (key.as_str(), value));
        let actual_inputs: Vec<_> = [("inputs_embeds", &rows), ("position_ids", &pos)]
            .into_iter()
            .chain(cache_inputs.clone())
            .collect();
        let ref_inputs: Vec<_> = [("input_ids", &wanted), ("position_ids", &pos)]
            .into_iter()
            .chain(cache_inputs)
            .collect();
        let out = actual.run(&actual_inputs).unwrap();
        let want = reference.run(&ref_inputs).unwrap();
        assert_eq!(out.len(), want.len());
        cache.clear();
        for ((port, actual), want) in actual.outputs().iter().zip(out).zip(want) {
            assert_eq!(actual.shape, want.shape, "{}", port.name);
            near(&actual.to_vec_f32(), &want.to_vec_f32(), &port.name);
            if port.name.starts_with("present.") {
                cache.insert(
                    port.name.replacen("present.", "past_key_values.", 1),
                    actual,
                );
            }
        }
    }
    let ids = Tensor::from_i64(&[1, 2], &[1, 2]).unwrap();
    assert!(
        embed
            .run(&[
                ("input_ids", &ids),
                ("image_features", &image),
                ("video_features", &empty)
            ])
            .is_err()
    );
}

#[test]
fn smollm3_resolves_nope_and_local_masks_without_conflating_them() {
    for explicit in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = fixture();
        fixture.rotary_split_half = true;
        fixture.layers_without_rotary = vec![if explicit { 0 } else { 1 }];
        fixture.layer_windows = Some(vec![None, Some(2)]);
        fixture.wire.retain(|(name, ..)| name != "output.weight");
        fixture.weights.remove("output.weight");
        let mut config = config();
        config["model_type"] = json!("smollm3");
        config["architectures"] = json!(["SmolLM3ForCausalLM"]);
        config["pretraining_tp"] = json!(2);
        config["use_sliding_window"] = json!(true);
        config["sliding_window"] = json!(2);
        config
            .as_object_mut()
            .unwrap()
            .remove("tie_word_embeddings");
        if explicit {
            config["no_rope_layers"] = json!([0, 1]);
            config["layer_types"] = json!(["full_attention", "sliding_attention"]);
        } else {
            config["no_rope_layer_interval"] = json!(2);
        }
        let tensors = hf_tensors(&fixture, false, "F32");
        let windows = write_checkpoint(root.path(), &config, &tensors, false);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(&imported, &tensors, &windows, &admission, 1, true);
        assert!(imported.weights.named_initializer(HEAD_KEY).is_none());
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| node.op_type == "RotaryEmbedding")
                .count(),
            2,
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        if explicit {
            config["no_rope_layers"] = json!([0, 2]);
            write_config(root.path(), &config);
            reject(root.path(), "flags (0 skips RoPE, 1 uses RoPE)");
        } else {
            config["no_rope_layer_interval"] = json!(0);
            write_config(root.path(), &config);
            reject(root.path(), "no_rope_layer_interval=0");
        }
    }
}

#[test]
fn starcoder2_matches_plain_gelu_affine_layer_norm_and_windowed_decode() {
    for bias in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let fixture = oracle::starcoder2(bias);
        let mut config = config();
        config["model_type"] = json!("starcoder2");
        config["architectures"] = json!(["Starcoder2ForCausalLM"]);
        config["hidden_size"] = json!(fixture.hidden);
        config["intermediate_size"] = json!(2 * fixture.hidden);
        config["use_bias"] = json!(bias);
        config["hidden_act"] = json!("gelu_pytorch_tanh");
        config["norm_epsilon"] = json!(1e-5);
        config["norm_type"] = json!("layer_norm");
        config["mlp_type"] = json!("default");
        config["sliding_window"] = json!(fixture.attention_window);
        for field in ["rms_norm_eps", "tie_word_embeddings"] {
            config.as_object_mut().unwrap().remove(field);
        }
        let mut tensors = hf_tensors(&fixture, false, "F32");
        for tensor in &mut tensors {
            tensor.name = tensor
                .name
                .replace(".mlp.up_proj.", ".mlp.c_fc.")
                .replace(".mlp.down_proj.", ".mlp.c_proj.");
        }
        let windows = write_checkpoint(root.path(), &config, &tensors, bias);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if bias { 2 } else { 1 },
            true,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        if bias {
            config["norm_type"] = json!("rms_norm");
            write_config(root.path(), &config);
            reject(root.path(), "use the original affine layer_norm");
        }
    }
}

#[test]
fn phi_preserves_parallel_residual_partial_rope_and_logits_bias() {
    for tied in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let fixture = oracle::phi(tied);
        let mut config = config();
        config["model_type"] = json!("phi");
        config["architectures"] = json!(["PhiForCausalLM"]);
        config["hidden_size"] = json!(fixture.hidden);
        config["intermediate_size"] = json!(2 * fixture.hidden);
        config["hidden_act"] = json!("gelu_new");
        config["layer_norm_eps"] = json!(1e-5);
        config["partial_rotary_factor"] = json!(0.55);
        config["embd_pdrop"] = json!(0.0);
        config["resid_pdrop"] = json!(0.1);
        config["tie_word_embeddings"] = json!(tied);
        config.as_object_mut().unwrap().remove("rms_norm_eps");
        let mut tensors = hf_tensors(&fixture, false, "F32");
        for tensor in &mut tensors {
            tensor.name = tensor
                .name
                .replace(".mlp.up_proj.", ".mlp.fc1.")
                .replace(".mlp.down_proj.", ".mlp.fc2.")
                .replace(".self_attn.o_proj.", ".self_attn.dense.")
                .replace("model.norm.", "model.final_layernorm.");
        }
        let windows = write_checkpoint(root.path(), &config, &tensors, tied);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if tied { 2 } else { 1 },
            tied,
        );
        assert_eq!(imported.weights.named_initializer(HEAD_KEY).is_none(), tied);
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        config["qk_layernorm"] = json!(true);
        write_config(root.path(), &config);
        reject(root.path(), "shared Q/K norm weights");
    }
}

#[test]
fn gemma_keeps_original_rms_scales_and_rounds_the_embedding_gain_in_graph() {
    for (dtype, name, tied) in [("F32", "float32", false), ("BF16", "bfloat16", true)] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = fixture();
        fixture.rotary_split_half = true;
        fixture.gelu_tanh = true;
        fixture.embedding_gain = (fixture.hidden as f64).sqrt() as f32;
        for (key, values) in &mut fixture.weights {
            if key.contains("norm") {
                for (i, value) in values.iter_mut().enumerate() {
                    *value = i as f32 * 0.06 - 0.21;
                }
            }
            if tied {
                for value in values {
                    *value = half::bf16::from_f32(*value).to_f32();
                }
            }
        }
        if tied {
            fixture.embedding_gain = half::bf16::from_f32(fixture.embedding_gain).to_f32();
            fixture.wire.retain(|(key, ..)| key != "output.weight");
            fixture.weights.remove("output.weight");
        }
        let tensors = hf_tensors(&fixture, false, dtype);
        for (key, values) in &mut fixture.weights {
            if key.contains("norm") {
                for value in values {
                    *value += 1.;
                }
            }
        }
        let mut config = config();
        config["model_type"] = json!("gemma");
        config["architectures"] = json!(["GemmaForCausalLM"]);
        config["head_dim"] = json!(HEAD);
        config["hidden_act"] = json!(if tied { "gelu" } else { "gelu_pytorch_tanh" });
        config["hidden_activation"] = Value::Null;
        config["torch_dtype"] = json!(name);
        if tied {
            config
                .as_object_mut()
                .unwrap()
                .remove("tie_word_embeddings");
        }
        let windows = write_checkpoint(root.path(), &config, &tensors, tied);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if tied { 2 } else { 1 },
            tied,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        assert_eq!(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| {
                    node.op_type == "Cast"
                        && node.attr("to").and_then(Attribute::as_int)
                            == Some(i64::from(DataType::BFloat16.to_onnx()))
                })
                .count(),
            usize::from(tied),
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        config["use_bidirectional_attention"] = json!(true);
        write_config(root.path(), &config);
        reject(
            root.path(),
            "incompatible with GemmaForCausalLM causal export",
        );
    }
}

#[test]
fn gemma2_matches_sandwich_norm_alternating_windows_and_independent_caps() {
    for explicit in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::gemma2(explicit);
        let tensors = hf_tensors_with_keys(&fixture, false, "F32", gemma_sandwich_key);
        for (key, values) in &mut fixture.weights {
            if key.contains("norm") {
                for value in values {
                    *value += 1.;
                }
            }
        }
        let mut config = config();
        config["model_type"] = json!("gemma2");
        config["architectures"] = json!(["Gemma2ForCausalLM"]);
        config["hidden_act"] = json!("gelu_pytorch_tanh");
        config["head_dim"] = json!(HEAD);
        config["sliding_window"] = json!(2);
        config["cache_implementation"] = json!("hybrid");
        config["query_pre_attn_scalar"] = json!(25.);
        config["attn_logit_softcapping"] = json!(fixture.attention_softcap);
        config["final_logit_softcapping"] = json!(fixture.final_softcap);
        if explicit {
            config.as_object_mut().unwrap().remove("hidden_act");
            config["hidden_activation"] = json!("gelu_pytorch_tanh");
            config["layer_types"] = json!(["full_attention", "sliding_attention"]);
        }
        let windows = write_checkpoint(root.path(), &config, &tensors, explicit);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if explicit { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        if explicit {
            config["final_logit_softcapping"] = json!(0);
            write_config(root.path(), &config);
            reject(root.path(), "finite and positive, or null");
        }
    }
}

fn gemma_sandwich_key(key: &str) -> String {
    let name = hf_key(key);
    if key.ends_with(".ffn_norm.weight") {
        name.replace(".post_attention_layernorm.", ".pre_feedforward_layernorm.")
    } else {
        name
    }
}

#[test]
fn vaultgemma_keeps_pre_ffn_offset_norm_and_alternating_attention() {
    let root = tempfile::tempdir().unwrap();
    let mut fixture = oracle::gemma2(false);
    fixture.post_attention_norm = false;
    fixture.post_ffn_norm = false;
    fixture.wire.retain(|(key, ..)| {
        !key.ends_with(".post_attention_norm.weight") && !key.ends_with(".post_ffw_norm.weight")
    });
    for (key, values) in &mut fixture.weights {
        if key.contains("norm") {
            for value in values {
                *value -= 1.;
            }
        }
    }
    let tensors = hf_tensors_with_keys(&fixture, false, "F32", gemma_sandwich_key);
    for (key, values) in &mut fixture.weights {
        if key.contains("norm") {
            for value in values {
                *value += 1.;
            }
        }
    }
    let mut cfg = config();
    cfg["model_type"] = json!("vaultgemma");
    cfg["architectures"] = json!(["VaultGemmaForCausalLM"]);
    cfg.as_object_mut().unwrap().remove("hidden_act");
    cfg["hidden_activation"] = json!("gelu_pytorch_tanh");
    cfg["head_dim"] = json!(HEAD);
    cfg["sliding_window"] = json!(2);
    cfg["query_pre_attn_scalar"] = json!(25.);
    cfg["attn_logit_softcapping"] = json!(fixture.attention_softcap);
    cfg["final_logit_softcapping"] = json!(fixture.final_softcap);
    let windows = write_checkpoint(root.path(), &cfg, &tensors, false);
    let admission = Arc::new(Admission::default());
    let imported = import(root.path(), admission.clone());
    assert_original(&imported, &tensors, &windows, &admission, 1, false);
    assert_eq!(imported.model.graph.opset_import(""), Some(29));
    for opt in ["none", "all"] {
        check_trace(
            imported.model.graph.clone(),
            imported.weights.clone(),
            opt,
            &fixture,
            false,
        );
    }
}

#[test]
fn seed_oss_separates_bias_roles_with_a_query_width_larger_than_hidden() {
    for output_bias in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let fixture = oracle::seed_oss(output_bias);
        let tensors = hf_tensors(&fixture, false, "F32");
        let mut cfg = config();
        cfg["model_type"] = json!("seed_oss");
        cfg["architectures"] = json!(["SeedOssForCausalLM"]);
        cfg["head_dim"] = json!(HEAD);
        cfg["num_attention_heads"] = json!(3);
        cfg["rope_scaling"] = json!({"rope_type":"default"});
        if output_bias {
            cfg["attention_bias"] = json!(false);
            cfg["attention_out_bias"] = json!(true);
        }
        let windows = write_checkpoint(root.path(), &cfg, &tensors, false);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(&imported, &tensors, &windows, &admission, 1, false);
        assert_eq!(imported.model.graph.opset_import(""), Some(29));
        for opt in ["none", "all"] {
            check_trace(
                imported.model.graph.clone(),
                imported.weights.clone(),
                opt,
                &fixture,
                false,
            );
        }
    }
}

#[test]
fn gemma3_text_preserves_independent_global_and_local_rope_and_original_qk_scales() {
    for nested in [false, true] {
        let root = tempfile::tempdir().unwrap();
        let mut fixture = oracle::gemma3(nested);
        let tensors = hf_tensors_with_keys(&fixture, false, "F32", gemma_sandwich_key);
        for (key, values) in &mut fixture.weights {
            if key.contains("norm") {
                for value in values {
                    *value += 1.;
                }
            }
        }
        let mut config = config();
        config["model_type"] = json!("gemma3_text");
        config["architectures"] = json!(["Gemma3ForCausalLM"]);
        config["hidden_act"] = json!("gelu_pytorch_tanh");
        config["head_dim"] = json!(HEAD);
        config["sliding_window"] = json!(2);
        config["cache_implementation"] = json!("hybrid");
        config["query_pre_attn_scalar"] = json!(25.);
        config.as_object_mut().unwrap().remove("rope_theta");
        if nested {
            config["layer_types"] = json!(["sliding_attention", "full_attention"]);
            config["rope_parameters"] = json!({
                "full_attention": {"rope_type": "linear", "factor": 2., "rope_theta": 1000000.},
                "sliding_attention": {"rope_type": "linear", "factor": 3., "rope_theta": 10000.},
            });
        } else {
            config["rope_scaling"] = json!({"rope_type": "linear", "factor": 2.});
            config["rope_local_base_freq"] = json!(10000.);
            config["sliding_window_pattern"] = json!(2);
        }
        let windows = write_checkpoint(root.path(), &config, &tensors, nested);
        let admission = Arc::new(Admission::default());
        let imported = import(root.path(), admission.clone());
        assert_original(
            &imported,
            &tensors,
            &windows,
            &admission,
            if nested { 2 } else { 1 },
            false,
        );
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for optimization in ["none", "all"] {
            check_trace(
                graph.clone(),
                imported.weights.clone(),
                optimization,
                &fixture,
                false,
            );
        }
        if nested {
            config["rope_parameters"]["sliding_attention"]["factor"] = json!(0);
            write_config(root.path(), &config);
            reject(root.path(), "sliding_attention.factor=0");
        }
    }
}

#[test]
fn rejects_unsupported_configuration_and_original_tensor_contracts() {
    let root = tempfile::tempdir().unwrap();
    let tensors = hf_tensors(&fixture(), true, "F32");
    write_checkpoint(root.path(), &config(), &tensors, false);
    for (field, value) in [
        ("model_type", json!("custom")),
        ("architectures", json!(["CustomCausalLM"])),
        ("auto_map", json!({"AutoModel": "custom.Code"})),
        ("num_key_value_heads", json!(3)),
        ("head_dim", json!(3)),
        ("hidden_act", json!("gelu")),
        ("rms_norm_eps", json!(0)),
        ("attention_bias", json!(true)),
        ("mlp_bias", json!(true)),
        ("rope_scaling", json!({"rope_type": "llama3"})),
        (
            "rope_parameters",
            json!({"rope_type": "linear", "rope_theta": 10000.}),
        ),
        ("torch_dtype", json!("float8")),
        ("dtype", json!("float16")),
        ("quantization_config", json!({"quant_method": "awq"})),
    ] {
        let mut changed = config();
        changed[field] = value;
        write_config(root.path(), &changed);
        reject(root.path(), field);
    }
    let mut undeclared = config();
    undeclared.as_object_mut().unwrap().remove("torch_dtype");
    write_config(root.path(), &undeclared);
    reject(root.path(), "explicitly declared float32");
    let mut tied = config();
    tied["tie_word_embeddings"] = json!(true);
    write_config(root.path(), &tied);
    reject(root.path(), "explicit lm_head.weight differs");
    write_config(root.path(), &config());
    for (key, expected) in [(HEAD_KEY, "requires an independent lm_head.weight"), (Q, Q)] {
        let missing: Vec<_> = tensors.iter().filter(|t| t.name != key).collect();
        write_shard(&root.path().join(SINGLE), &missing);
        reject(root.path(), expected);
    }
    for (key, shape) in [
        (K, vec![HIDDEN, HEAD]),
        (V, vec![HIDDEN, HEAD]),
        (
            "model.layers.0.mlp.down_proj.weight",
            vec![2 * HIDDEN, HIDDEN],
        ),
    ] {
        let mut transposed = tensors.clone();
        transposed.iter_mut().find(|t| t.name == key).unwrap().shape = shape;
        write_shard(
            &root.path().join(SINGLE),
            &transposed.iter().collect::<Vec<_>>(),
        );
        reject(root.path(), &format!("tensor {key:?} has"));
    }
    let mut wrong_layers = config();
    wrong_layers["num_hidden_layers"] = json!(1);
    write_checkpoint(root.path(), &wrong_layers, &tensors, false);
    reject(
        root.path(),
        "unexpected checkpoint tensor \"model.layers.1.",
    );
}

#[test]
fn rejects_missing_duplicate_mismatched_and_unconfined_shards() {
    let root = tempfile::tempdir().unwrap();
    let root = root.path();
    let params = hf_tensors(&fixture(), true, "F32");
    write_checkpoint(root, &config(), &params, true);
    let path = root.join(INDEX);
    let original = fs::read(&path).unwrap();
    let map: Value = serde_json::from_slice(&original).unwrap();
    let mut bad = map.clone();
    let previous = bad["weight_map"][K].as_str().unwrap();
    bad["weight_map"][K] = json!(if previous == SHARD_A {
        SHARD_B
    } else {
        SHARD_A
    });
    fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
    reject(root, "but the index declares");
    bad = map.clone();
    bad["weight_map"]["extra.weight"] = json!(SHARD_A);
    fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
    reject(root, "that tensor is missing");
    bad = map.clone();
    bad["weight_map"][K] = json!("../escape.safetensors");
    fs::write(&path, serde_json::to_vec(&bad).unwrap()).unwrap();
    reject(root, "confined");
    fs::write(
        &path,
        format!(r#"{{"weight_map":{{"{K}":"{SHARD_A}","{K}":"{SHARD_B}"}}}}"#),
    )
    .unwrap();
    reject(root, "duplicate weight_map key");
    fs::write(&path, original).unwrap();
    fs::remove_file(root.join(SHARD_B)).unwrap();
    reject(root, SHARD_B);
    write_shard(&root.join(SHARD_B), &[&params[0]]);
    reject(root, "is duplicated in shard");
    write_shard(&root.join(SINGLE), &params.iter().collect::<Vec<_>>());
    reject(root, "exactly one of");
}
