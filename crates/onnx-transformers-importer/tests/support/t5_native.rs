use super::{Admission, SourceTensor, Weights, write_mapped_checkpoint};
use nxrt_session::Tensor;
use onnx_transformers_importer::{ImportOptions, import_encoder_decoder_checkpoint};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, num::NonZeroUsize, sync::Arc};

const HIDDEN: usize = 4;
const WIDTH: usize = 3;
const HEADS: usize = 2;
const PROJECTION: usize = HEADS * WIDTH;
const FF: usize = 5;
const VOCAB: usize = 7;
const BUCKETS: usize = 8;
const DISTANCE: usize = 8;
const EPS: f32 = 1e-6;
const ENCODER_LAYERS: usize = 2;
const DECODER_LAYERS: usize = 2;

fn config() -> Value {
    json!({
        "model_type":"t5", "architectures":["T5ForConditionalGeneration"],
        "d_model":HIDDEN, "d_ff":FF, "d_kv":WIDTH, "num_heads":HEADS,
        "num_layers":ENCODER_LAYERS, "num_decoder_layers":DECODER_LAYERS, "vocab_size":VOCAB,
        "relative_attention_num_buckets":BUCKETS, "relative_attention_max_distance":DISTANCE,
        "layer_norm_epsilon":EPS, "decoder_start_token_id":0, "dtype":"float32",
        "dropout_rate":0.1, "n_positions":24
    })
}

fn weights(gated: bool, independent_head: bool) -> Weights {
    let mut store = Weights::new();
    let mut seed = 0x9372a519u32;
    let mut generate = |stem: &str, shape: &[usize], center: f32| {
        let values = (0..shape.iter().product())
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                center + (seed >> 24) as f32 * (0.9 / 255.) - 0.45
            })
            .collect();
        store.insert(
            format!("{stem}.weight"),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    };
    generate("shared", &[VOCAB, HIDDEN], 0.);
    if independent_head {
        generate("lm_head", &[VOCAB, HIDDEN], 0.);
    }
    for (stack, layers) in [("encoder", ENCODER_LAYERS), ("decoder", DECODER_LAYERS)] {
        for i in 0..layers {
            let prefix = format!("{stack}.block.{i}");
            let mut attention = |layer, kind| {
                let stem = format!("{prefix}.layer.{layer}.{kind}");
                for proj in ["q", "k", "v"] {
                    generate(&format!("{stem}.{proj}"), &[PROJECTION, HIDDEN], 0.);
                }
                generate(&format!("{stem}.o"), &[HIDDEN, PROJECTION], 0.);
                generate(&format!("{prefix}.layer.{layer}.layer_norm"), &[HIDDEN], 1.);
            };
            attention(0, "SelfAttention");
            let mlp = if stack == "decoder" {
                attention(1, "EncDecAttention");
                2
            } else {
                1
            };
            let stem = format!("{prefix}.layer.{mlp}");
            generate(&format!("{stem}.layer_norm"), &[HIDDEN], 1.);
            if gated {
                generate(&format!("{stem}.DenseReluDense.wi_0"), &[FF, HIDDEN], 0.);
                generate(&format!("{stem}.DenseReluDense.wi_1"), &[FF, HIDDEN], 0.);
            } else {
                generate(&format!("{stem}.DenseReluDense.wi"), &[FF, HIDDEN], 0.);
            }
            generate(&format!("{stem}.DenseReluDense.wo"), &[HIDDEN, FF], 0.);
        }
        generate(&format!("{stack}.final_layer_norm"), &[HIDDEN], 1.);
        generate(
            &format!("{stack}.block.0.layer.0.SelfAttention.relative_attention_bias"),
            &[BUCKETS, HEADS],
            0.,
        );
    }
    store
}

type Rows = Vec<Vec<f32>>;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rows(weights: &Weights, stem: &str, width: usize) -> Rows {
    weights[&format!("{stem}.weight")]
        .values
        .chunks_exact(width)
        .map(<[f32]>::to_vec)
        .collect()
}

fn project(weights: &Weights, stem: &str, x: &[f32]) -> Vec<f32> {
    rows(weights, stem, x.len())
        .iter()
        .map(|w| dot(w, x))
        .collect()
}

fn norm(weights: &Weights, stem: &str, x: &Rows) -> Rows {
    let scale = &weights[&format!("{stem}.weight")].values;
    x.iter()
        .map(|row| {
            let rms = (dot(row, row) / HIDDEN as f32 + EPS).sqrt();
            row.iter().zip(scale).map(|(v, s)| v / rms * s).collect()
        })
        .collect()
}

fn bucket(delta: isize, causal: bool) -> usize {
    let count = if causal { BUCKETS } else { BUCKETS / 2 };
    let offset = if !causal && delta > 0 { count } else { 0 };
    let n = delta.unsigned_abs();
    let exact = count / 2;
    offset
        + if n < exact {
            n
        } else {
            let fraction = (n as f64 / exact as f64).ln() / (DISTANCE as f64 / exact as f64).ln();
            (exact + (fraction * (count - exact) as f64) as usize).min(count - 1)
        }
}

fn attention(
    weights: &Weights,
    stem: &str,
    inputs: (&Rows, &Rows),
    mask: &[i64],
    relative: Option<(&Rows, bool)>,
) -> Rows {
    let (query, source) = inputs;
    let k: Rows = source
        .iter()
        .map(|x| project(weights, &format!("{stem}.k"), x))
        .collect();
    let v: Rows = source
        .iter()
        .map(|x| project(weights, &format!("{stem}.v"), x))
        .collect();
    let mut out = Vec::new();
    for (i, x) in query.iter().enumerate() {
        let query = project(weights, &format!("{stem}.q"), x);
        let mut context = [0.; PROJECTION];
        for h in 0..HEADS {
            let range = h * WIDTH..(h + 1) * WIDTH;
            let scores: Vec<_> = (0..source.len())
                .map(|j| {
                    if mask[j] == 0 || relative.is_some_and(|(_, causal)| causal && j > i) {
                        f32::NEG_INFINITY
                    } else {
                        dot(&k[j][range.clone()], &query[range.clone()])
                            + relative.map_or(0., |(bias, causal)| {
                                bias[bucket(j as isize - i as isize, causal)][h]
                            })
                    }
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = scores.iter().map(|s| (s - max).exp()).sum();
            for j in 0..source.len() {
                let prob = (scores[j] - max).exp() / total;
                for d in range.clone() {
                    context[d] += prob * v[j][d];
                }
            }
        }
        out.push(project(weights, &format!("{stem}.o"), &context));
    }
    out
}

fn residual(x: &mut Rows, y: Rows) {
    for (x, y) in x.iter_mut().flatten().zip(y.into_iter().flatten()) {
        *x += y;
    }
}

fn stack(weights: &Weights, ids: &[i64], mask: &[i64], encoder: Option<&Rows>) -> Rows {
    let embedding = rows(weights, "shared", HIDDEN);
    let mut x = ids
        .iter()
        .map(|&id| embedding[id as usize].clone())
        .collect();
    let decoder = encoder.is_some();
    let (stack, layers, mlp) = if decoder {
        ("decoder", DECODER_LAYERS, 2)
    } else {
        ("encoder", ENCODER_LAYERS, 1)
    };
    let decoder_mask = vec![1; ids.len()];
    for i in 0..layers {
        let stem = format!("{stack}.block.{i}.layer");
        let local = format!("{stem}.0.SelfAttention.relative_attention_bias");
        let shared = format!("{stack}.block.0.layer.0.SelfAttention.relative_attention_bias");
        let bias = rows(
            weights,
            if weights.contains_key(&format!("{local}.weight")) {
                &local
            } else {
                &shared
            },
            HEADS,
        );
        let n = norm(weights, &format!("{stem}.0.layer_norm"), &x);
        residual(
            &mut x,
            attention(
                weights,
                &format!("{stem}.0.SelfAttention"),
                (&n, &n),
                if decoder { &decoder_mask } else { mask },
                Some((&bias, decoder)),
            ),
        );
        if let Some(encoder) = encoder {
            let n = norm(weights, &format!("{stem}.1.layer_norm"), &x);
            residual(
                &mut x,
                attention(
                    weights,
                    &format!("{stem}.1.EncDecAttention"),
                    (&n, encoder),
                    mask,
                    None,
                ),
            );
        }
        let n = norm(weights, &format!("{stem}.{mlp}.layer_norm"), &x);
        let stem = format!("{stem}.{mlp}.DenseReluDense");
        residual(
            &mut x,
            n.iter()
                .map(|x| {
                    let y: Vec<_> = if weights.contains_key(&format!("{stem}.wi_0.weight")) {
                        let gate = project(weights, &format!("{stem}.wi_0"), x);
                        let up = project(weights, &format!("{stem}.wi_1"), x);
                        gate.into_iter()
                            .zip(up)
                            .map(|(g, u)| super::tanh_gelu(g) * u)
                            .collect()
                    } else {
                        project(weights, &format!("{stem}.wi"), x)
                            .into_iter()
                            .map(|y| y.max(0.))
                            .collect()
                    };
                    project(weights, &format!("{stem}.wo"), &y)
                })
                .collect(),
        );
    }
    norm(weights, &format!("{stack}.final_layer_norm"), &x)
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 3e-5, "element {i}: got {a}, expected {b}");
    }
}

#[test]
fn t5_native_matches_masked_encoder_and_cached_decoder() {
    assert_native(
        &config(),
        weights(false, false),
        "shared",
        1. / (HIDDEN as f32).sqrt(),
        true,
    );
}

#[test]
fn t5_v11_uses_gated_gelu_and_unscaled_heads() {
    let mut config = config();
    config.as_object_mut().unwrap().remove("n_positions");
    config["feed_forward_proj"] = json!("gated-gelu");
    config["tie_word_embeddings"] = json!(false);
    assert_native(&config, weights(true, true), "lm_head", 1., false);

    config["tie_word_embeddings"] = json!(true);
    config["scale_decoder_outputs"] = json!(false);
    config["dense_act_fn"] = json!("gelu_new");
    config["is_gated_act"] = json!(true);
    assert_native(&config, weights(true, false), "shared", 1., false);
}

#[test]
fn mt5_defaults_to_gated_gelu_and_never_scales_logits() {
    let mut config = config();
    config["model_type"] = json!("mt5");
    config["architectures"] = json!(["MT5ForConditionalGeneration"]);
    config["tokenizer_class"] = json!("T5Tokenizer");
    assert_native(&config, weights(true, true), "lm_head", 1., false);
}

fn assert_native(config: &Value, weights: Weights, head: &str, scale: f32, duplicate: bool) {
    let root = tempfile::tempdir().unwrap();
    let shared = &weights["shared.weight"];
    let aliases = [(
        "lm_head.weight",
        shared.shape.as_slice(),
        shared.values.as_slice(),
    )];
    write_mapped_checkpoint(
        root.path(),
        &weights,
        config,
        |key| Some(key.into()),
        if duplicate { &aliases } else { &[] },
    );
    let imported = import_encoder_decoder_checkpoint(
        root.path(),
        Arc::new(Admission),
        ImportOptions {
            context_limit: NonZeroUsize::new(12),
            ..Default::default()
        },
    )
    .unwrap_or_else(|err| panic!("{err:#}"));
    let encoder = imported.encoder;
    let decoder = imported.decoder;
    assert_eq!(decoder.max_sequence_length, 12);
    assert_eq!(decoder.decoder_start_token_id, Some(0));
    assert_eq!(decoder.state_groups.len(), DECODER_LAYERS);
    // Cached decoder blocks share the same causal positions, even when
    // different tables are used for the additive relative bias.
    assert_eq!(
        decoder
            .graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "LessOrEqual")
            .count(),
        1
    );
    let mut branches = Vec::new();
    for (idx, (graph, store)) in [
        (encoder.graph, imported.encoder_weights),
        (decoder.graph, imported.decoder_weights),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        match store.named_initializer("lm_head.weight") {
            Some(bound) => {
                assert_eq!((idx, head), (1, "lm_head"));
                assert!(store.external_mmap_provenance(bound.weight()).is_some());
                assert_eq!(
                    store.bytes(bound.weight()).unwrap(),
                    weights["lm_head.weight"]
                        .values
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>(),
                );
            }
            None => assert!(idx == 0 || head == "shared"),
        }
        let bound = store.named_initializer("shared.weight").unwrap();
        assert!(store.external_mmap_provenance(bound.weight()).is_some());
        let stored_bytes = store.bytes(bound.weight()).unwrap();
        assert_eq!(
            stored_bytes,
            shared
                .values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let address = stored_bytes.as_ptr();
        branches.push((graph, store, address));
    }
    assert_eq!(
        branches[0].2, branches[1].2,
        "branches must retain the same mapped embedding bytes"
    );
    let ids = [2, 5, 1, 0, 3, 5];
    let mask = [1, 1, 1, 0, 1, 0];
    let target = [0, 1, 6, 2, 5, 3, 1];
    let enc_ref = stack(&weights, &ids, &mask, None);
    let enc_unmasked = stack(&weights, &ids, &[1; 6], None);
    assert!(
        enc_ref
            .iter()
            .flatten()
            .zip(enc_unmasked.iter().flatten())
            .any(|(a, b)| (a - b).abs() > 0.01)
    );
    let logits = |mask| {
        stack(&weights, &target, mask, Some(&enc_ref))
            .iter()
            .flat_map(|x| project(&weights, head, x).into_iter().map(|v| v * scale))
            .collect::<Vec<_>>()
    };
    let dec_ref = logits(&mask);
    let cross_unmasked = logits(&[1; 6]);
    assert!(
        dec_ref
            .iter()
            .zip(cross_unmasked)
            .any(|(a, b)| (a - b).abs() > 0.01)
    );
    let other_gain = if scale == 1. {
        1. / (HIDDEN as f32).sqrt()
    } else {
        scale.recip()
    };
    assert!(dec_ref.iter().any(|a| (a - a * other_gain).abs() > 0.01));
    if head == "lm_head" {
        let tied = stack(&weights, &target, &mask, Some(&enc_ref))
            .iter()
            .flat_map(|x| project(&weights, "shared", x))
            .collect::<Vec<_>>();
        assert!(dec_ref.iter().zip(tied).any(|(a, b)| (a - b).abs() > 0.01));
    }
    let encoder_ids = Tensor::from_i64(&[1, ids.len()], &ids).unwrap();
    let encoder_mask = Tensor::from_i64(&[1, mask.len()], &mask).unwrap();
    for optimization in ["none", "all"] {
        let build = |index: usize| {
            let (graph, weights, _) = &branches[index];
            crate::checked_model(graph.clone(), weights.clone())
                .execution_provider(crate::cpu_for_test(optimization))
                .build()
                .unwrap()
        };
        let enc = build(0)
            .run(&[
                ("input_ids", &encoder_ids),
                ("attention_mask", &encoder_mask),
            ])
            .unwrap();
        close(
            &enc[0].to_vec_f32(),
            &enc_ref.iter().flatten().copied().collect::<Vec<_>>(),
        );
        let mut dec = build(1);
        let mut past: Vec<_> = (0..2 * DECODER_LAYERS)
            .map(|_| Tensor::from_f32(&[1, HEADS, 0, WIDTH], &[]).unwrap())
            .collect();
        // Two calls expose loss of causal offsets, reused cache or cross-mask broadcasting.
        for (start, end) in [(0, 5), (5, target.len())] {
            let ids = Tensor::from_i64(&[1, end - start], &target[start..end]).unwrap();
            let mut feeds = BTreeMap::from([
                ("input_ids".to_owned(), &ids),
                ("encoder_hidden_states".to_owned(), &enc[0]),
                ("encoder_attention_mask".to_owned(), &encoder_mask),
            ]);
            for (i, pair) in past.chunks_exact(2).enumerate() {
                feeds.insert(format!("past_key_values.{i}.key"), &pair[0]);
                feeds.insert(format!("past_key_values.{i}.value"), &pair[1]);
            }
            let refs: Vec<_> = feeds
                .iter()
                .map(|(name, tensor)| (name.as_str(), *tensor))
                .collect();
            let mut out = dec.run(&refs).unwrap();
            let logits = out.remove(0);
            close(&logits.to_vec_f32(), &dec_ref[start * VOCAB..end * VOCAB]);
            assert_eq!(out.len(), 2 * DECODER_LAYERS);
            assert!(
                out.iter()
                    .all(|state| state.shape == [1, HEADS, end, WIDTH])
            );
            past = out;
        }
    }
}

#[test]
fn t5_rejects_unproven_config_and_tied_aliases() {
    let root = tempfile::tempdir().unwrap();
    let weights = weights(false, false);
    let mut config = config();
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config,
        |key| Some(key.into()),
        &[("lm_head.weight", &[VOCAB, HIDDEN], &[0.; VOCAB * HIDDEN])],
    );
    let error = |options| {
        let err = import_encoder_decoder_checkpoint(root.path(), Arc::new(Admission), options)
            .err()
            .unwrap();
        format!("{err:#}")
    };
    assert!(
        error(ImportOptions::default()).contains("\"lm_head.weight\" differs from shared.weight")
    );
    write_mapped_checkpoint(
        root.path(),
        &weights,
        &config,
        |key| Some(key.into()),
        &[(
            "decoder.embed_tokens.weight",
            &[VOCAB, HIDDEN],
            &[0.; VOCAB * HIDDEN],
        )],
    );
    assert!(error(ImportOptions::default()).contains("differs from shared.weight"));
    for (key, value, message) in [
        (
            "feed_forward_proj",
            json!("gated-unknown"),
            "supply a relu or gated-gelu checkpoint",
        ),
        (
            "dense_act_fn",
            json!("gelu"),
            "disagrees with feed_forward_proj",
        ),
        (
            "is_gated_act",
            json!(true),
            "disagrees with feed_forward_proj",
        ),
        (
            "relative_attention_max_distance",
            json!(4),
            "must exceed half",
        ),
        (
            "n_positions",
            Value::Null,
            "provide an explicit import context_limit",
        ),
    ] {
        let prior = config[key].clone();
        config[key] = value;
        fs::write(
            root.path().join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        assert!(
            error(ImportOptions::default()).contains(message),
            "{key}: {}",
            error(ImportOptions::default())
        );
        config[key] = prior;
    }
}

#[test]
fn standalone_encoder_matches_masked_reference_and_rejects_decoder_tensors() {
    for (gated, umt5) in [(false, false), (true, false), (true, true)] {
        let mut cfg = config();
        cfg["architectures"] = json!(["T5EncoderModel"]);
        cfg["gradient_checkpointing"] = json!(false);
        cfg["feed_forward_proj"] = json!(if gated { "gated-gelu" } else { "relu" });
        let mut weights = weights(gated, false);
        weights.retain(|key, _| !key.starts_with("decoder."));
        let root = tempfile::tempdir().unwrap();
        let import = |dir: &std::path::Path| {
            onnx_transformers_importer::import_t5_encoder_checkpoint(
                dir,
                Arc::new(Admission),
                ImportOptions::default(),
            )
        };
        if umt5 {
            cfg["model_type"] = json!("umt5");
            cfg["architectures"] = json!(["UMT5EncoderModel"]);
            cfg.as_object_mut().unwrap().remove("feed_forward_proj");
            let incomplete = tempfile::tempdir().unwrap();
            write_mapped_checkpoint(
                incomplete.path(),
                &weights,
                &cfg,
                |key| Some(key.into()),
                &[],
            );
            assert!(import(incomplete.path()).is_err());
            weights.insert(
                "encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight".into(),
                SourceTensor {
                    shape: vec![BUCKETS, HEADS],
                    values: (0..BUCKETS * HEADS).map(|i| (i % 5) as f32).collect(),
                },
            );
        }
        write_mapped_checkpoint(root.path(), &weights, &cfg, |key| Some(key.into()), &[]);
        let model = import(root.path()).unwrap();
        let ids = [1, 3, 0];
        let mask = [1, 1, 0];
        let expected = stack(&weights, &ids, &mask, None);
        let pair = onnx_transformers_importer::import_t5_encoder_batch(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            std::num::NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        let other = stack(&weights, &[2, 1, 3], &[1, 1, 1], None);
        let dynamic = onnx_transformers_importer::import_t5_encoder_batch(
            root.path(),
            Arc::new(Admission),
            ImportOptions::default(),
            None,
        )
        .unwrap();
        for optimization in ["none", "all"] {
            let output =
                crate::checked_model(model.encoder.graph.clone(), model.encoder_weights.clone())
                    .execution_provider(crate::cpu_for_test(optimization))
                    .build()
                    .unwrap()
                    .run(&[
                        ("input_ids", &Tensor::from_i64(&[1, 3], &ids).unwrap()),
                        ("attention_mask", &Tensor::from_i64(&[1, 3], &mask).unwrap()),
                    ])
                    .unwrap();
            close(
                &output[0].to_vec_f32(),
                &expected.iter().flatten().copied().collect::<Vec<_>>(),
            );
            let batched =
                crate::checked_model(pair.encoder.graph.clone(), pair.encoder_weights.clone())
                    .execution_provider(crate::cpu_for_test(optimization))
                    .build()
                    .unwrap()
                    .run(&[
                        (
                            "input_ids",
                            &Tensor::from_i64(&[2, 3], &[1, 3, 0, 2, 1, 3]).unwrap(),
                        ),
                        (
                            "attention_mask",
                            &Tensor::from_i64(&[2, 3], &[1, 1, 0, 1, 1, 1]).unwrap(),
                        ),
                    ])
                    .unwrap();
            assert_eq!(&batched[0].shape[..2], &[2, 3]);
            let mut session = crate::checked_model(
                dynamic.encoder.graph.clone(),
                dynamic.encoder_weights.clone(),
            )
            .execution_provider(crate::cpu_for_test(optimization))
            .build()
            .unwrap();
            for n in [2, 1, 2] {
                let active = session
                    .run(&[
                        (
                            "input_ids",
                            &Tensor::from_i64(&[n, 3], &[1, 3, 0, 2, 1, 3][..n * 3]).unwrap(),
                        ),
                        (
                            "attention_mask",
                            &Tensor::from_i64(&[n, 3], &[1, 1, 0, 1, 1, 1][..n * 3]).unwrap(),
                        ),
                    ])
                    .unwrap();
                assert_eq!(&active[0].shape[..2], &[n, 3]);
                close(
                    &active[0].to_vec_f32(),
                    &if n == 1 {
                        output[0].to_vec_f32()
                    } else {
                        batched[0].to_vec_f32()
                    },
                );
            }
            close(
                &batched[0].to_vec_f32(),
                &expected
                    .iter()
                    .chain(&other)
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            );
        }
        let shared = &weights["shared.weight"];
        let extra = tempfile::tempdir().unwrap();
        write_mapped_checkpoint(
            extra.path(),
            &weights,
            &cfg,
            |key| Some(key.into()),
            &[("lm_head.weight", &shared.shape, &shared.values)],
        );
        let err = import(extra.path()).err().unwrap();
        assert!(format!("{err:#}").contains("unexpected T5 tensor"));
    }
}

#[test]
fn standalone_encoder_selects_only_declared_half_variants() {
    use nxrt_ir::DataType;
    let mut weights = weights(false, false);
    weights.retain(|key, _| !key.starts_with("decoder."));
    for (tag, dtype, storage) in [
        ("fp16", "float16", DataType::Float16),
        ("bf16", "bfloat16", DataType::BFloat16),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let mut cfg = config();
        cfg["architectures"] = json!(["T5EncoderModel"]);
        cfg["dtype"] = json!(dtype);
        super::write_checkpoint_storage(
            root,
            &weights,
            &cfg,
            |k| Some(k.into()),
            &[],
            None,
            storage,
        );
        let single = root.join(format!("model.{tag}.safetensors"));
        fs::rename(root.join("model.safetensors"), &single).unwrap();
        let import = || {
            onnx_transformers_importer::import_t5_encoder_checkpoint(
                root,
                Arc::new(Admission),
                ImportOptions::default(),
            )
        };
        import().unwrap();
        let shard = format!("model.{tag}-00001-of-00001.safetensors");
        let map = weights
            .keys()
            .map(|k| (k, &shard))
            .collect::<BTreeMap<_, _>>();
        fs::write(
            root.join(format!("model.safetensors.index.{tag}.json")),
            json!({"weight_map":map}).to_string(),
        )
        .unwrap();
        assert!(import().is_err());
        fs::rename(single, root.join(shard)).unwrap();
        import().unwrap();
        let default = root.join("model.safetensors.index.json");
        fs::write(&default, b"invalid").unwrap();
        assert!(import().is_err());
        fs::remove_file(default).unwrap();
        cfg["dtype"] = json!("float32");
        fs::write(root.join("config.json"), cfg.to_string()).unwrap();
        assert!(import().is_err());
    }
}
