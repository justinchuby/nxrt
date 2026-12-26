use super::{Admission, SourceTensor, Weights, gelu_exact, write_mapped_checkpoint};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_absolute_seq2seq_checkpoint};
use serde_json::{Value, json};
use std::{num::NonZeroUsize, sync::Arc};

const HIDDEN: usize = 9;
const VOCAB: usize = 9;
const TARGET: usize = 8;
const POSITIONS: usize = 8;
const ENCODER_HEADS: usize = 1;
const DECODER_HEADS: usize = 3;
const ENCODER_FFN: usize = 7;
const DECODER_FFN: usize = 5;
const SHARED: &str = "model.shared.weight";
const ENCODER_EMBEDDING: &str = "model.encoder.embed_tokens.weight";
const DECODER_EMBEDDING: &str = "model.decoder.embed_tokens.weight";
const OUTPUT: &str = "lm_head.weight";
const BIAS: &str = "final_logits_bias";

#[derive(Clone, Copy)]
enum Embedding {
    Plain,
    NormalizeToken,
    NormalizeSum,
}

#[derive(Clone, Copy)]
enum Vocabulary {
    Shared,
    Split { tied: bool },
}

impl Vocabulary {
    fn embedding(self, decoder: bool) -> &'static str {
        match (self, decoder) {
            (Self::Shared, _) => SHARED,
            (Self::Split { .. }, false) => ENCODER_EMBEDDING,
            (Self::Split { .. }, true) => DECODER_EMBEDDING,
        }
    }

    fn logits(self) -> &'static str {
        match self {
            Self::Split { tied: false } => OUTPUT,
            _ => self.embedding(true),
        }
    }

    fn target_size(self) -> usize {
        match self {
            Self::Shared => VOCAB,
            Self::Split { .. } => TARGET,
        }
    }
}

#[derive(Clone, Copy)]
struct Layout {
    pre_norm: bool,
    scale_embedding: bool,
    position_offset: usize,
    embedding: [Embedding; 2],
    sinusoidal: bool,
    counted_pad: Option<i64>,
    position_tables: [bool; 2],
    vocabulary: Vocabulary,
}

const BART: Layout = Layout {
    pre_norm: false,
    scale_embedding: true,
    position_offset: 2,
    embedding: [Embedding::NormalizeSum; 2],
    sinusoidal: false,
    counted_pad: None,
    position_tables: [true; 2],
    vocabulary: Vocabulary::Shared,
};
const MBART: Layout = Layout {
    pre_norm: true,
    ..BART
};
const BLENDERBOT: Layout = Layout {
    pre_norm: true,
    position_offset: 0,
    embedding: [Embedding::Plain; 2],
    sinusoidal: false,
    counted_pad: None,
    ..BART
};
const BLENDERBOT_SMALL: Layout = Layout {
    pre_norm: false,
    embedding: [Embedding::NormalizeSum, Embedding::NormalizeToken],
    ..BLENDERBOT
};
const PEGASUS: Layout = Layout {
    sinusoidal: true,
    ..BLENDERBOT
};
const M2M100: Layout = Layout {
    counted_pad: Some(3),
    position_tables: [false; 2],
    ..BLENDERBOT
};
const MARIAN: Layout = Layout {
    pre_norm: false,
    position_tables: [false; 2],
    ..BLENDERBOT
};

fn config() -> Value {
    json!({
        "model_type": "bart", "architectures": ["BartForConditionalGeneration"],
        "d_model": HIDDEN, "vocab_size": VOCAB, "max_position_embeddings": POSITIONS,
        "encoder_layers": 1, "decoder_layers": 1,
        "encoder_attention_heads": ENCODER_HEADS, "decoder_attention_heads": DECODER_HEADS,
        "encoder_ffn_dim": ENCODER_FFN, "decoder_ffn_dim": DECODER_FFN,
        "scale_embedding": true, "activation_function": "gelu", "torch_dtype": "float32"
    })
}

fn weights(layout: Layout) -> Weights {
    let mut store = Weights::new();
    let mut seed = 0x7d558e39u32;
    let mut tensor = |key: String, shape: &[usize], center: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (seed >> 24) as f32 * (0.9 / 255.) - 0.45
            })
            .collect();
        store.insert(
            key,
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    tensor(
        layout.vocabulary.embedding(false).into(),
        &[VOCAB, HIDDEN],
        0.,
    );
    let target = layout.vocabulary.target_size();
    if let Vocabulary::Split { tied } = layout.vocabulary {
        tensor(DECODER_EMBEDDING.into(), &[target, HIDDEN], 0.);
        if !tied {
            tensor(OUTPUT.into(), &[target, HIDDEN], 0.);
        }
    }
    if layout.counted_pad.is_none() {
        tensor(BIAS.into(), &[1, target], 0.);
    }
    for (stack, ffn, cross) in [
        ("model.encoder", ENCODER_FFN, false),
        ("model.decoder", DECODER_FFN, true),
    ] {
        if layout.position_tables[usize::from(cross)] {
            tensor(
                format!("{stack}.embed_positions.weight"),
                &[POSITIONS + layout.position_offset, HIDDEN],
                0.,
            );
        }
        let layer = format!("{stack}.layers.0");
        for (stem, out, inp) in [
            (format!("{layer}.fc1"), ffn, HIDDEN),
            (format!("{layer}.fc2"), HIDDEN, ffn),
        ] {
            tensor(format!("{stem}.weight"), &[out, inp], 0.);
            tensor(format!("{stem}.bias"), &[out], 0.);
        }
        let norm = |tensor: &mut dyn FnMut(String, &[usize], f32), stem: &str| {
            tensor(format!("{stem}.weight"), &[HIDDEN], 1.);
            tensor(format!("{stem}.bias"), &[HIDDEN], 0.);
        };
        if !matches!(layout.embedding[usize::from(cross)], Embedding::Plain) {
            norm(&mut tensor, &format!("{stack}.layernorm_embedding"));
        }
        if layout.pre_norm {
            norm(&mut tensor, &format!("{stack}.layer_norm"));
        }
        norm(&mut tensor, &format!("{layer}.final_layer_norm"));
        for kind in if cross {
            &["self_attn", "encoder_attn"][..]
        } else {
            &["self_attn"][..]
        } {
            let stem = format!("{layer}.{kind}");
            for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                tensor(format!("{stem}.{name}.weight"), &[HIDDEN, HIDDEN], 0.);
                tensor(format!("{stem}.{name}.bias"), &[HIDDEN], 0.);
            }
            norm(&mut tensor, &format!("{stem}_layer_norm"));
        }
    }
    if layout.sinusoidal {
        let values: Vec<_> = (0..POSITIONS).flat_map(sequential_position).collect();
        for stack in ["encoder", "decoder"] {
            store
                .get_mut(&format!("model.{stack}.embed_positions.weight"))
                .unwrap()
                .values = values.clone();
        }
    }
    store
}

type Rows = Vec<Vec<f32>>;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn project(weights: &Weights, stem: &str, x: &[f32]) -> Vec<f32> {
    weights[&format!("{stem}.weight")]
        .values
        .chunks_exact(x.len())
        .zip(&weights[&format!("{stem}.bias")].values)
        .map(|(row, bias)| dot(row, x) + bias)
        .collect()
}

fn norm(weights: &Weights, stem: &str, x: &[f32]) -> Vec<f32> {
    let mean = x.iter().sum::<f32>() / HIDDEN as f32;
    let variance = x.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / HIDDEN as f32;
    let inv_std = (variance + 1e-5).sqrt().recip();
    let scale = &weights[&format!("{stem}.weight")].values;
    let bias = &weights[&format!("{stem}.bias")].values;
    x.iter()
        .zip(scale.iter().zip(bias))
        .map(|(x, (s, b))| (x - mean) * inv_std * s + b)
        .collect()
}

fn add(left: &[f32], right: &[f32]) -> Vec<f32> {
    left.iter().zip(right).map(|(a, b)| a + b).collect()
}

fn attention(
    weights: &Weights,
    stem: &str,
    heads: usize,
    query: &Rows,
    source: Option<&Rows>,
    mask: &[i64],
    (causal, pre_norm): (bool, bool),
) -> Rows {
    let norm_stem = format!("{stem}_layer_norm");
    let normalized;
    let query_input = if pre_norm {
        normalized = query.iter().map(|x| norm(weights, &norm_stem, x)).collect();
        &normalized
    } else {
        query
    };
    let source = source.unwrap_or(query_input);
    let project_rows = |rows: &Rows, role: &str| {
        rows.iter()
            .map(|x| project(weights, &format!("{stem}.{role}"), x))
            .collect::<Rows>()
    };
    let keys = project_rows(source, "k_proj");
    let values = project_rows(source, "v_proj");
    let width = HIDDEN / heads;
    project_rows(query_input, "q_proj")
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let mut context = [0.; HIDDEN];
            for head in 0..heads {
                let part = head * width..(head + 1) * width;
                let scores: Vec<_> = keys
                    .iter()
                    .enumerate()
                    .map(|(j, key)| {
                        let score =
                            dot(&q[part.clone()], &key[part.clone()]) / (width as f32).sqrt();
                        if mask[j] == 0 || causal && i < j {
                            score + f32::MIN
                        } else {
                            score
                        }
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::MIN, f32::max);
                let probabilities: Vec<_> = scores.iter().map(|&s| (s - max).exp()).collect();
                let sum: f32 = probabilities.iter().sum();
                for (p, value) in probabilities.iter().zip(&values) {
                    for lane in part.clone() {
                        context[lane] += (p / sum) * value[lane];
                    }
                }
            }
            let output = project(weights, &format!("{stem}.out_proj"), &context);
            let residual = add(&query[i], &output);
            if pre_norm {
                residual
            } else {
                norm(weights, &norm_stem, &residual)
            }
        })
        .collect()
}

fn stack(
    weights: &Weights,
    ids: &[i64],
    mask: &[i64],
    cross: Option<(&Rows, &[i64])>,
    layout: Layout,
    chunk_ends: &[usize],
) -> Rows {
    let (stack, heads) = if cross.is_some() {
        ("model.decoder", DECODER_HEADS)
    } else {
        ("model.encoder", ENCODER_HEADS)
    };
    let layer = format!("{stack}.layers.0");
    let tokens = &weights[layout.vocabulary.embedding(cross.is_some())].values;
    let positions = weights.get(&format!("{stack}.embed_positions.weight"));
    let embedding = layout.embedding[usize::from(cross.is_some())];
    let norm_stem = format!("{stack}.layernorm_embedding");
    let rows = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let scale = if layout.scale_embedding {
                (HIDDEN as f32).sqrt()
            } else {
                1.
            };
            let token: Vec<_> = (0..HIDDEN)
                .map(|j| tokens[id as usize * HIDDEN + j] * scale)
                .collect();
            let generated;
            let pos = if let Some(pad) = layout.counted_pad {
                let start = chunk_ends
                    .iter()
                    .copied()
                    .take_while(|&end| end <= i)
                    .last()
                    .unwrap_or(0);
                let visible = ids[start..=i].iter().filter(|&&id| id != pad).count();
                generated = counted_position(id, pad, start + visible);
                &generated[..]
            } else if let Some(positions) = positions {
                let position = (i + layout.position_offset) * HIDDEN;
                &positions.values[position..position + HIDDEN]
            } else {
                generated = sequential_position(i);
                &generated[..]
            };
            match embedding {
                Embedding::Plain => add(&token, pos),
                Embedding::NormalizeToken => add(&norm(weights, &norm_stem, &token), pos),
                Embedding::NormalizeSum => norm(weights, &norm_stem, &add(&token, pos)),
            }
        })
        .collect::<Rows>();
    let mut rows = attention(
        weights,
        &format!("{layer}.self_attn"),
        heads,
        &rows,
        None,
        mask,
        (cross.is_some(), layout.pre_norm),
    );
    if let Some((source, source_mask)) = cross {
        rows = attention(
            weights,
            &format!("{layer}.encoder_attn"),
            heads,
            &rows,
            Some(source),
            source_mask,
            (false, layout.pre_norm),
        );
    }
    rows.iter()
        .map(|row| {
            let stem = format!("{layer}.final_layer_norm");
            let normalized;
            let input = if layout.pre_norm {
                normalized = norm(weights, &stem, row);
                &normalized
            } else {
                row
            };
            let mut up = project(weights, &format!("{layer}.fc1"), input);
            for x in &mut up {
                *x = if layout.counted_pad.is_some() {
                    x.max(0.)
                } else {
                    gelu_exact(*x)
                };
            }
            let down = project(weights, &format!("{layer}.fc2"), &up);
            let residual = add(row, &down);
            if layout.pre_norm {
                norm(weights, &format!("{stack}.layer_norm"), &residual)
            } else {
                norm(weights, &stem, &residual)
            }
        })
        .collect()
}

fn counted_position(id: i64, pad: i64, count: usize) -> [f32; HIDDEN] {
    let mut row = [0.; HIDDEN];
    if id != pad {
        let half = HIDDEN / 2;
        for lane in 0..half {
            let phase =
                (pad as usize + count) as f64 / 10_000_f64.powf(lane as f64 / (half - 1) as f64);
            row[lane] = phase.sin() as f32;
            row[lane + half] = phase.cos() as f32;
        }
    }
    row
}

fn sequential_position(index: usize) -> [f32; HIDDEN] {
    std::array::from_fn(|channel| {
        let split = HIDDEN.div_ceil(2);
        let phase = index as f64 / 10_000_f64.powf(2. * (channel % split) as f64 / HIDDEN as f64);
        if channel < split {
            phase.sin() as f32
        } else {
            phase.cos() as f32
        }
    })
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 5e-5, "element {i}: got {a}, expected {b}");
    }
}

#[test]
fn bart_native_masked_encoder_and_prefix_decoder_match_scalar() {
    check_cache_parity(&config(), BART, Some(2));
}

#[test]
fn plbart_and_prompt_free_mvp_preserve_distinct_defaults_and_cached_logits() {
    let mut plbart = config();
    plbart["model_type"] = json!("plbart");
    plbart["architectures"] = json!(["PLBartForConditionalGeneration"]);
    plbart.as_object_mut().unwrap().remove("scale_embedding");
    check_cache_parity(&plbart, BART, None);

    let mut mvp = config();
    mvp["model_type"] = json!("mvp");
    mvp["architectures"] = json!(["MvpForConditionalGeneration"]);
    mvp["use_prompt"] = json!(false);
    mvp["prompt_length"] = json!(100);
    mvp["prompt_mid_dim"] = json!(800);
    mvp.as_object_mut().unwrap().remove("scale_embedding");
    check_cache_parity(
        &mvp,
        Layout {
            scale_embedding: false,
            ..BART
        },
        Some(2),
    );
}

fn mbart_config() -> Value {
    let mut cfg = config();
    cfg["model_type"] = json!("mbart");
    cfg["architectures"] = json!(["MBartForConditionalGeneration"]);
    cfg["normalize_before"] = json!(true);
    cfg["add_final_layer_norm"] = json!(true);
    cfg["tokenizer_class"] = json!("MBart50Tokenizer");
    cfg["output_past"] = json!(true);
    cfg
}

#[test]
fn mbart_native_pre_normalizes_and_reuses_cached_attention_rows() {
    check_cache_parity(&mbart_config(), MBART, None);
}

#[test]
fn blenderbot_native_without_embedding_norm_uses_zero_based_cached_positions() {
    let mut cfg = config();
    cfg["model_type"] = json!("blenderbot");
    cfg["architectures"] = json!(["BlenderbotForConditionalGeneration"]);
    cfg["normalize_before"] = json!(true);
    cfg["normalize_embedding"] = json!(false);
    cfg["add_final_layer_norm"] = json!(true);
    cfg["extra_pos_embeddings"] = json!(0);
    cfg["layernorm_variant"] = json!("prelayernorm");
    check_cache_parity(&cfg, BLENDERBOT, Some(1));
}

#[test]
fn blenderbot_small_native_normalizes_decoder_words_before_position_addition() {
    let mut cfg = config();
    cfg["model_type"] = json!("blenderbot-small");
    cfg["architectures"] = json!(["BlenderbotSmallForConditionalGeneration"]);
    cfg["normalize_embedding"] = json!(true);
    cfg["extra_pos_embeddings"] = json!(0);
    cfg["layernorm_variant"] = json!("xlm");
    cfg["do_blenderbot_90_layernorm"] = json!(true);
    check_cache_parity(&cfg, BLENDERBOT_SMALL, Some(1));
}

#[test]
fn pegasus_native_retains_frozen_sinusoidal_tables_for_cached_positions() {
    let mut cfg = config();
    cfg["model_type"] = json!("pegasus");
    cfg["architectures"] = json!(["PegasusForConditionalGeneration"]);
    cfg["normalize_before"] = json!(true);
    cfg["normalize_embedding"] = json!(false);
    cfg["add_final_layer_norm"] = json!(true);
    cfg["static_position_embeddings"] = json!(true);
    cfg["extra_pos_embeddings"] = json!(0);
    check_cache_parity(&cfg, PEGASUS, Some(0));
}

#[test]
fn pegasus_does_not_replace_a_missing_checkpoint_position_table() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config();
    cfg["model_type"] = json!("pegasus");
    cfg["architectures"] = json!(["PegasusForConditionalGeneration"]);
    let missing = "model.encoder.embed_positions.weight";
    write_mapped_checkpoint(
        root.path(),
        &weights(PEGASUS),
        &cfg,
        |name| (name != missing).then(|| name.into()),
        &[],
    );
    let Err(err) = import_absolute_seq2seq_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions::default(),
    ) else {
        panic!("must not synthesize a replacement position table");
    };
    assert!(format!("{err:#}").contains(missing));
}

#[test]
fn m2m100_native_positions_count_chunk_tokens_on_top_of_physical_cache_length() {
    let mut cfg = config();
    cfg["model_type"] = json!("m2m_100");
    cfg["architectures"] = json!(["M2M100ForConditionalGeneration"]);
    cfg["pad_token_id"] = json!(3);
    cfg["tokenizer_class"] = json!("NllbTokenizer");
    let fields = cfg.as_object_mut().unwrap();
    fields.remove("activation_function");
    fields.remove("scale_embedding");
    check_cache_parity(&cfg, M2M100, Some(2));
}

#[test]
fn m2m100_rejects_missing_pad_id_and_saved_position_tables() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = config();
    cfg["model_type"] = json!("m2m_100");
    cfg["architectures"] = json!(["M2M100ForConditionalGeneration"]);
    let source = weights(M2M100);
    let key = "model.encoder.embed_positions.weight";
    let import_error = || {
        let Err(err) = import_absolute_seq2seq_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("must reject unsupported M2M100 position metadata or tensors");
        };
        format!("{err:#}")
    };
    cfg["pad_token_id"] = Value::Null;
    write_mapped_checkpoint(root.path(), &source, &cfg, |name| Some(name.into()), &[]);
    assert!(import_error().contains("pad_token_id"));
    cfg["pad_token_id"] = json!(3);
    write_mapped_checkpoint(
        root.path(),
        &source,
        &cfg,
        |name| Some(name.into()),
        &[(key, &[POSITIONS, HIDDEN], &[0.; POSITIONS * HIDDEN])],
    );
    assert!(import_error().contains(key));
}

fn marian_config() -> Value {
    let mut cfg = config();
    cfg["model_type"] = json!("marian");
    cfg["architectures"] = json!(["MarianMTModel"]);
    cfg["static_position_embeddings"] = json!(true);
    cfg["normalize_embedding"] = json!(false);
    cfg["decoder_start_token_id"] = json!(1);
    cfg["pad_token_id"] = json!(1);
    cfg["bad_words_ids"] = json!([[1]]);
    cfg
}

#[test]
fn marian_regenerates_omitted_positions_for_shared_vocabulary() {
    check_cache_parity(&marian_config(), MARIAN, Some(1));
}

#[test]
fn marian_preserves_supplied_target_positions_and_distinct_token_tables() {
    for tied in [false, true] {
        let mut cfg = marian_config();
        cfg["share_encoder_decoder_embeddings"] = json!(false);
        cfg["tie_word_embeddings"] = json!(tied);
        cfg["decoder_vocab_size"] = json!(TARGET);
        let layout = Layout {
            vocabulary: Vocabulary::Split { tied },
            position_tables: [false, true],
            ..MARIAN
        };
        check_cache_parity(&cfg, layout, Some(1));
    }
}

#[test]
fn marian_rejects_mismatched_target_vocabulary_and_invalid_saved_positions() {
    let root = tempfile::tempdir().unwrap();
    let mut cfg = marian_config();
    let source = weights(MARIAN);
    let error = || {
        let Err(err) = import_absolute_seq2seq_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("must reject inconsistent Marian checkpoint");
        };
        format!("{err:#}")
    };
    cfg["decoder_vocab_size"] = json!(TARGET);
    write_mapped_checkpoint(root.path(), &source, &cfg, |name| Some(name.into()), &[]);
    assert!(error().contains("requires matching source and target vocabularies"));
    let key = "model.decoder.embed_positions.weight";
    write_mapped_checkpoint(
        root.path(),
        &source,
        &marian_config(),
        |name| Some(name.into()),
        &[(key, &[1, HIDDEN], &[0.; HIDDEN])],
    );
    assert!(error().contains(key));
}

fn check_cache_parity(cfg: &Value, layout: Layout, decoder_start: Option<u32>) {
    let root = tempfile::tempdir().unwrap();
    let weights = weights(layout);
    let target_size = layout.vocabulary.target_size();
    let head = &weights[layout.vocabulary.logits()];
    let aliases: Vec<_> = match layout.vocabulary {
        Vocabulary::Shared => [ENCODER_EMBEDDING, DECODER_EMBEDDING, OUTPUT].as_slice(),
        Vocabulary::Split { tied: true } => [OUTPUT].as_slice(),
        Vocabulary::Split { tied: false } => &[],
    }
    .iter()
    .map(|&name| (name, head.shape.as_slice(), head.values.as_slice()))
    .collect();
    write_mapped_checkpoint(root.path(), &weights, cfg, |key| Some(key.into()), &aliases);
    let imported = import_absolute_seq2seq_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions {
            context_limit: NonZeroUsize::new(6),
            ..Default::default()
        },
    )
    .unwrap_or_else(|err| panic!("{err:#}"));
    assert_eq!(imported.max_sequence_length, 6);
    assert_eq!(imported.decoder_start_token_id, decoder_start);
    assert_eq!(imported.vocab_size, VOCAB);
    assert_eq!(imported.decoder_vocab_size, target_size);
    let mut shared_ranges = Vec::new();
    for (stack, graph, store) in [
        (
            "model.encoder",
            &imported.encoder,
            &imported.encoder_weights,
        ),
        (
            "model.decoder",
            imported.decoder.graph(),
            &imported.decoder_weights,
        ),
    ] {
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        for &(alias, _, _) in &aliases {
            assert!(store.named_initializer(alias).is_none());
        }
        let embedding_key = layout.vocabulary.embedding(stack == "model.decoder");
        let bound = store.named_initializer(embedding_key).unwrap();
        shared_ranges.push(store.external_mmap_provenance(bound.weight()).unwrap());
        assert_eq!(bound.weight().dims(), weights[embedding_key].shape);
        assert_eq!(
            store.bytes(bound.weight()).unwrap(),
            weights[embedding_key]
                .values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        if layout.pre_norm {
            for kind in ["weight", "bias"] {
                let key = format!("{stack}.layer_norm.{kind}");
                let bound = store.named_initializer(&key).unwrap();
                let expected: Vec<_> = weights[&key]
                    .values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                assert_eq!(store.bytes(bound.weight()).unwrap(), expected);
                assert!(store.external_mmap_provenance(bound.weight()).is_some());
            }
        }
        let key = format!("{stack}.embed_positions.weight");
        if !layout.position_tables[usize::from(stack == "model.decoder")] {
            assert!(store.named_initializer(&key).is_none());
            let op = if layout.counted_pad.is_some() {
                "CumSum"
            } else {
                "Sin"
            };
            assert!(graph.nodes().values().any(|n| n.op_type == op));
            continue;
        }
        let bound = store.named_initializer(&key).unwrap();
        let original: Vec<_> = weights[&key]
            .values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        assert_eq!(
            bound.weight().dims(),
            [POSITIONS + layout.position_offset, HIDDEN]
        );
        assert_eq!(store.bytes(bound.weight()).unwrap(), original);
        assert!(store.external_mmap_provenance(bound.weight()).is_some());
    }
    match layout.vocabulary {
        Vocabulary::Shared => assert_eq!(shared_ranges[0], shared_ranges[1]),
        Vocabulary::Split { .. } => assert_ne!(shared_ranges[0], shared_ranges[1]),
    }
    if matches!(layout.vocabulary, Vocabulary::Split { tied: false }) {
        let bound = imported.decoder_weights.named_initializer(OUTPUT).unwrap();
        assert!(
            imported
                .decoder_weights
                .external_mmap_provenance(bound.weight())
                .is_some()
        );
        assert_eq!(
            imported.decoder_weights.bytes(bound.weight()).unwrap(),
            head.values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
    }
    let bias = imported.decoder_weights.named_initializer(BIAS);
    if layout.counted_pad.is_some() {
        assert!(bias.is_none());
    } else {
        assert!(
            imported
                .decoder_weights
                .external_mmap_provenance(bias.unwrap().weight())
                .is_some()
        );
    }

    let source = [[2, 1, 4, 8, 0], [1, 0, 3, 5, 6]];
    let source_mask = [[1, 1, 0, 1, 0], [1, 0, 1, 0, 1]];
    let target = if layout.counted_pad.is_some() {
        [[2, 3, 4], [2, 6, 5]]
    } else {
        [[2, 7, 1], [2, 3, 5]]
    };
    let target_mask = [[1, 0, 1], [1, 1, 1]];
    let expected_encoder: Vec<_> = (0..source.len())
        .map(|batch| {
            stack(
                &weights,
                &source[batch],
                &source_mask[batch],
                None,
                layout,
                &[],
            )
        })
        .collect();
    let ids = Tensor::from_i64(&[2, 5], source.as_flattened()).unwrap();
    let mask = Tensor::from_i64(&[2, 5], source_mask.as_flattened()).unwrap();
    let mut encoder = InferenceSession::builder()
        .model_graph(imported.encoder, imported.encoder_weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let encoder_output = encoder
        .run(&[("input_ids", &ids), ("attention_mask", &mask)])
        .unwrap()
        .remove(0);
    assert_eq!(encoder_output.shape, [2, 5, HIDDEN]);
    let encoder_rows: Vec<_> = expected_encoder
        .iter()
        .flatten()
        .flatten()
        .copied()
        .collect();
    close(&encoder_output.to_vec_f32(), &encoder_rows);
    let feedback = imported.decoder.kv_feedback().unwrap();
    assert_eq!(feedback.len(), 1);
    let pair = &feedback[0];
    assert_eq!(pair.capacity.get(), 6);
    let graph = imported.decoder.graph();
    for (lane, role) in ["key", "value"].into_iter().enumerate() {
        assert_eq!(
            graph.value(pair.past[lane]).name.as_deref(),
            Some(format!("past_key_values.0.{role}").as_str()),
        );
        assert_eq!(
            graph.value(pair.present.unwrap()[lane]).name.as_deref(),
            Some(format!("present.0.{role}").as_str()),
        );
    }
    let mut decoder = InferenceSession::builder()
        .model_graph(imported.decoder.into_parts().0, imported.decoder_weights)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let width = HIDDEN / DECODER_HEADS;
    for ends in [[3].as_slice(), [2, 3].as_slice()] {
        let mut expected_logits = Vec::new();
        for batch in 0..target.len() {
            let dec = stack(
                &weights,
                &target[batch],
                &target_mask[batch],
                Some((&expected_encoder[batch], &source_mask[batch])),
                layout,
                ends,
            );
            for x in dec {
                expected_logits.extend(
                    head.values
                        .chunks_exact(HIDDEN)
                        .enumerate()
                        .map(|(i, row)| {
                            dot(row, &x) + weights.get(BIAS).map_or(0., |b| b.values[i])
                        }),
                );
            }
        }
        let empty = Tensor::zeros(DataType::Float32, vec![2, DECODER_HEADS, 0, width]).unwrap();
        let [mut key, mut value] = [empty.clone(), empty];
        let mut start = 0;
        for &end in ends {
            let chunk = target
                .iter()
                .flat_map(|row| row[start..end].iter().copied())
                .collect::<Vec<_>>();
            let prefix_mask = target_mask
                .iter()
                .flat_map(|row| row[..end].iter().copied())
                .collect::<Vec<_>>();
            let ids = Tensor::from_i64(&[2, end - start], &chunk).unwrap();
            let target_keep = Tensor::from_i64(&[2, end], &prefix_mask).unwrap();
            let [output, next_key, next_value]: [Tensor; 3] = decoder
                .run(&[
                    ("decoder_input_ids", &ids),
                    ("decoder_attention_mask", &target_keep),
                    ("encoder_hidden_states", &encoder_output),
                    ("encoder_attention_mask", &mask),
                    ("past_key_values.0.key", &key),
                    ("past_key_values.0.value", &value),
                ])
                .unwrap()
                .try_into()
                .unwrap();
            for (prev, next) in [(&key, &next_key), (&value, &next_value)] {
                assert_eq!(next.shape, [2, DECODER_HEADS, end, width]);
                if start > 0 {
                    for (prev, next) in prev
                        .to_vec_f32()
                        .chunks_exact(start * width)
                        .zip(next.to_vec_f32().chunks_exact(end * width))
                    {
                        assert_eq!(prev, &next[..start * width]);
                    }
                }
            }
            key = next_key;
            value = next_value;
            let expected = expected_logits
                .chunks_exact(3 * target_size)
                .flat_map(|batch| {
                    batch[start * target_size..end * target_size]
                        .iter()
                        .copied()
                })
                .collect::<Vec<_>>();
            assert_eq!(output.shape, [2, end - start, target_size]);
            close(&output.to_vec_f32(), &expected);
            start = end;
        }
    }
}

#[test]
fn bart_rejects_mismatched_tied_alias_and_reserved_position_rows() {
    let root = tempfile::tempdir().unwrap();
    let mut weights = weights(BART);
    let shared = &weights[SHARED];
    let mut distinct = shared.values.clone();
    distinct[0] += 1.;
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(),
        |key| Some(key.into()),
        &[("lm_head.weight", &shared.shape, &distinct)],
    );
    let error = || {
        let err = import_absolute_seq2seq_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        )
        .err()
        .expect("BART import must reject inconsistent original weights");
        format!("{err:#}")
    };
    assert!(error().contains("tied tensor \"lm_head.weight\" differs"));

    let name = "model.decoder.embed_positions.weight";
    let positions = weights.get_mut(name).unwrap();
    positions.shape[0] = POSITIONS;
    positions.values.truncate(POSITIONS * HIDDEN);
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config(),
        |key| Some(key.into()),
        &[],
    );
    let error = error();
    assert!(
        error.contains(name)
            && error.contains(&format!("expected Float32 [{}, {HIDDEN}]", POSITIONS + 2)),
        "{error}"
    );
}

#[test]
fn mbart_rejects_post_norm_flags_and_missing_original_stack_norm() {
    let root = tempfile::tempdir().unwrap();
    let original = weights(MBART);
    let mut cfg = mbart_config();
    let error = || {
        let Err(err) = import_absolute_seq2seq_checkpoint(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
        ) else {
            panic!("must reject inconsistent mBART profile");
        };
        format!("{err:#}")
    };
    for field in ["normalize_before", "add_final_layer_norm"] {
        cfg[field] = json!(false);
        write_mapped_checkpoint(root.path(), &original, &cfg, |name| Some(name.into()), &[]);
        assert!(error().contains(field));
        cfg[field] = json!(true);
    }
    let missing = "model.decoder.layer_norm.weight";
    write_mapped_checkpoint(
        root.path(),
        &original,
        &cfg,
        |name| (name != missing).then(|| name.into()),
        &[],
    );
    assert!(error().contains(missing));
}
