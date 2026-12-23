use super::{
    Admission, EPSILON, HEADS, HIDDEN, INTERMEDIATE, LAYERS, SourceTensor, VOCAB, Weights, add,
    gelu_exact, linear, norm,
    qa::{TENSORS, check_span},
    reference_blocks_with_bias, weights, write_mapped_checkpoint_with_positions,
};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{
    ImportOptions, import_encoder_checkpoint, import_masked_lm_checkpoint,
    import_question_answering_checkpoint,
};
use serde_json::json;
use std::sync::Arc;

const POSITIONS: usize = 134;
const SEQ: usize = 131;
const BIAS: &str = "encoder.relative_attention_bias.weight";

fn source_name(name: &str, bare: bool) -> Option<String> {
    if name.starts_with("embeddings.token_type_embeddings.") {
        return None;
    }
    if name.starts_with("lm_head.") {
        return if bare { None } else { Some(name.into()) };
    }
    let name = name
        .replace(".attention.self.query.", ".attention.attn.q.")
        .replace(".attention.self.key.", ".attention.attn.k.")
        .replace(".attention.self.value.", ".attention.attn.v.")
        .replace(".attention.output.dense.", ".attention.attn.o.")
        .replace(".attention.output.LayerNorm.", ".attention.LayerNorm.");
    Some(if bare { name } else { format!("mpnet.{name}") })
}

fn fixture() -> Weights {
    let mut w = weights();
    for (name, shape, seed) in [
        (
            "embeddings.position_embeddings.weight",
            &[POSITIONS, HIDDEN][..],
            1,
        ),
        (BIAS, &[32, HEADS][..], 5),
        ("lm_head.dense.weight", &[HIDDEN, HIDDEN][..], 6),
        ("lm_head.dense.bias", &[HIDDEN][..], 7),
        ("lm_head.layer_norm.weight", &[HIDDEN][..], 8),
        ("lm_head.layer_norm.bias", &[HIDDEN][..], 9),
        ("lm_head.bias", &[VOCAB][..], 10),
    ] {
        let values = (0..shape.iter().product())
            .map(|i| ((i * 13 + seed * 5) % 29) as f32 * 0.045 - 0.6)
            .collect();
        w.insert(
            name.into(),
            SourceTensor {
                shape: shape.to_vec(),
                values,
            },
        );
    }
    w
}

fn bucket(query: usize, key: usize) -> usize {
    let distance = query.abs_diff(key);
    let on_side = if distance < 8 {
        distance
    } else {
        (8 + ((distance as f32 / 8.).ln() / 16f32.ln() * 8.) as usize).min(15)
    };
    if key > query { 16 + on_side } else { on_side }
}

#[test]
fn mpnet_distinguishes_padding_aware_embedding_positions_from_physical_relative_bias() {
    let w = fixture();
    let ids: Vec<_> = (0..SEQ).map(|i| (i * 5 % VOCAB) as i64).collect();
    let keep: Vec<_> = (0..SEQ).map(|i| i64::from(i % 5 != 3)).collect();
    let words = &w["embeddings.word_embeddings.weight"].values;
    let table = &w["embeddings.position_embeddings.weight"].values;
    let mut position = 1;
    let input: Vec<_> = ids
        .iter()
        .map(|&id| {
            let row = if id == 1 {
                1
            } else {
                position += 1;
                position
            };
            let x = add(
                &words[id as usize * HIDDEN..(id as usize + 1) * HIDDEN],
                &table[row * HIDDEN..(row + 1) * HIDDEN],
            );
            norm(&w, "embeddings.LayerNorm", &x, EPSILON)
        })
        .collect();
    let hidden = reference_blocks_with_bias(
        &w,
        input,
        &keep,
        EPSILON,
        gelu_exact,
        0..LAYERS,
        |h, q, k| w[BIAS].values[bucket(q, k) * HEADS + h],
    );
    let lm_bias = &w["lm_head.bias"].values;
    let logits: Vec<_> = hidden
        .iter()
        .flat_map(|x| {
            let x: Vec<_> = linear(&w, "lm_head.dense", x)
                .into_iter()
                .map(gelu_exact)
                .collect();
            let r = norm(&w, "lm_head.layer_norm", &x, EPSILON);
            words
                .chunks_exact(HIDDEN)
                .zip(lm_bias)
                .map(move |(row, bias)| row.iter().zip(&r).map(|(a, b)| a * b).sum::<f32>() + bias)
        })
        .collect();
    let hidden: Vec<_> = hidden.into_iter().flatten().collect();
    for bare in [true, false] {
        let root = tempfile::tempdir().unwrap();
        let cfg = json!({
            "model_type":"mpnet", "architectures":["MPNetForMaskedLM"], "hidden_size":HIDDEN,
            "intermediate_size":INTERMEDIATE, "num_hidden_layers":LAYERS, "num_attention_heads":HEADS,
            "vocab_size":VOCAB, "max_position_embeddings":POSITIONS, "relative_attention_num_buckets":32,
            "pad_token_id":1, "layer_norm_eps":EPSILON, "hidden_act":"gelu", "dtype":"float32",
        });
        let positions: Vec<_> = (0..POSITIONS as i64).collect();
        let extras: &[(&str, &[usize], &[f32])] = if bare {
            &[]
        } else {
            &[
                ("lm_head.decoder.weight", &[VOCAB, HIDDEN], words),
                ("lm_head.decoder.bias", &[VOCAB], lm_bias),
            ]
        };
        write_mapped_checkpoint_with_positions(
            root.path(),
            &w,
            &cfg,
            |name| source_name(name, bare),
            extras,
            bare.then_some(("embeddings.position_ids", positions.as_slice())),
        );
        let (imported, expected, width, output) = if bare {
            (
                import_encoder_checkpoint(
                    root.path(),
                    Arc::new(Admission),
                    ImportOptions::default(),
                ),
                &hidden,
                HIDDEN,
                "hidden_states",
            )
        } else {
            (
                import_masked_lm_checkpoint(
                    root.path(),
                    Arc::new(Admission),
                    ImportOptions::default(),
                ),
                &logits,
                VOCAB,
                "logits",
            )
        };
        let imported = imported.unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(imported.model.graph.opset_import(""), Some(29));
        assert!(
            imported
                .model
                .graph
                .nodes()
                .values()
                .all(|n| n.is_default_domain())
        );
        let bias_name = source_name(BIAS, bare).unwrap();
        let bias_gathers = imported
            .model
            .graph
            .nodes()
            .values()
            .filter(|n| {
                n.op_type == "Gather"
                    && n.inputs()[0].is_some_and(|id| {
                        imported.model.graph.value(id).name.as_deref() == Some(bias_name.as_str())
                    })
            })
            .count();
        assert_eq!(
            bias_gathers, 1,
            "all layers reuse one computed relative bias"
        );
        assert_eq!(imported.model.output_name, output);
        assert_eq!(imported.model.max_sequence_length, POSITIONS - 2);
        for (name, tensor) in &w {
            let Some(name) = source_name(name, bare) else {
                continue;
            };
            let bound = imported.weights.named_initializer(&name).unwrap();
            assert_eq!(bound.weight().dims(), tensor.shape);
            assert_eq!(
                imported.weights.bytes(bound.weight()).unwrap(),
                tensor
                    .values
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            );
            assert!(
                imported
                    .weights
                    .external_mmap_provenance(bound.weight())
                    .is_some()
            );
        }
        for unused in [
            "embeddings.position_ids",
            "lm_head.decoder.weight",
            "lm_head.decoder.bias",
        ] {
            assert!(imported.weights.named_initializer(unused).is_none());
        }
        if !bare {
            let qa = tempfile::tempdir().unwrap();
            let mut cfg = cfg.clone();
            cfg["architectures"] = json!(["MPNetForQuestionAnswering"]);
            write_mapped_checkpoint_with_positions(
                qa.path(),
                &w,
                &cfg,
                |name| {
                    if name.starts_with("lm_head.") {
                        None
                    } else {
                        source_name(name, false)
                    }
                },
                TENSORS,
                None,
            );
            let qa = import_question_answering_checkpoint(
                qa.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{e:#}"));
            check_span(&qa, &ids, &keep, None, &hidden);
        }
        let ids = Tensor::from_i64(&[1, SEQ], &ids).unwrap();
        let keep = Tensor::from_i64(&[1, SEQ], &keep).unwrap();
        for optimize in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(imported.model.graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimize)
                .build()
                .unwrap();
            let outputs = session
                .run(&[("input_ids", &ids), ("attention_mask", &keep)])
                .unwrap();
            let [actual] = outputs.as_slice() else {
                panic!("expected one MPNet output")
            };
            assert_eq!(actual.shape, [1, SEQ, width]);
            let actual = actual.to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
                assert!((a - b).abs() < 5e-4, "{output}[{i}]: Native={a} scalar={b}");
            }
        }
        if bare {
            let invalid = tempfile::tempdir().unwrap();
            let mut positions = positions;
            positions.swap(70, 71);
            write_mapped_checkpoint_with_positions(
                invalid.path(),
                &w,
                &cfg,
                |n| source_name(n, true),
                &[],
                Some(("embeddings.position_ids", &positions)),
            );
            let error = import_encoder_checkpoint(
                invalid.path(),
                Arc::new(Admission),
                ImportOptions::default(),
            )
            .err()
            .expect("MPNet must reject a noncanonical serialized position buffer");
            assert!(format!("{error:#}").contains("is not the canonical sequence"));
        }
    }
}
