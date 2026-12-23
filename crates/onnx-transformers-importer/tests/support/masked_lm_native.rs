use super::{
    Admission, EPSILON, HIDDEN, INTERMEDIATE, LAYERS, POSITIONS, SourceTensor, VOCAB, Weights,
    config, distilbert_weight_key, gelu_exact, reference_encoder_with_layout, tanh_gelu, weights,
    write_mapped_checkpoint_with_positions,
};
use nxrt_ir::DataType;
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use onnx_transformers_importer::{ImportOptions, import_masked_lm_checkpoint};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc};

#[derive(Clone, Copy)]
pub(super) enum Family {
    Bert,
    MegatronBert,
    DistilBert,
    Roberta,
    XlmRoberta,
    XlmRobertaXl,
    RobertaPreLayerNorm,
    Camembert,
    Data2VecText,
}

impl Family {
    fn has_embedding_norm(self) -> bool {
        !matches!(self, Self::XlmRobertaXl | Self::MegatronBert)
    }

    fn pre_residual_norm(self) -> bool {
        matches!(
            self,
            Self::XlmRobertaXl | Self::RobertaPreLayerNorm | Self::MegatronBert
        )
    }

    pub(super) fn fixture(self) -> Weights {
        let mut weights = weights();
        if matches!(
            self,
            Self::Camembert | Self::XlmRobertaXl | Self::RobertaPreLayerNorm
        ) {
            let segments = weights
                .get_mut("embeddings.token_type_embeddings.weight")
                .unwrap();
            segments.shape[0] = 1;
            segments.values.truncate(HIDDEN);
        }
        if !self.has_embedding_norm() {
            for suffix in ["weight", "bias"] {
                let value = weights
                    .remove(&format!("embeddings.LayerNorm.{suffix}"))
                    .unwrap();
                weights.insert(format!("encoder.LayerNorm.{suffix}"), value);
            }
        }
        if matches!(self, Self::RobertaPreLayerNorm) {
            for (suffix, values) in [
                ("weight", vec![0.8, 1.2, 0.6, 1.1]),
                ("bias", vec![0.18, -0.07, 0.04, -0.22]),
            ] {
                weights.insert(
                    format!("encoder.LayerNorm.{suffix}"),
                    SourceTensor {
                        shape: vec![HIDDEN],
                        values,
                    },
                );
            }
        }
        weights
    }

    pub(super) fn segment_ids(self) -> [i64; 3] {
        if matches!(
            self,
            Self::Camembert | Self::XlmRobertaXl | Self::RobertaPreLayerNorm
        ) {
            [0; 3]
        } else {
            [0, 1, 1]
        }
    }

    pub(super) fn padding_offset(self) -> bool {
        matches!(
            self,
            Self::Roberta
                | Self::XlmRoberta
                | Self::XlmRobertaXl
                | Self::Camembert
                | Self::RobertaPreLayerNorm
                | Self::Data2VecText
        )
    }

    pub(super) fn encoder_activation(self) -> fn(f32) -> f32 {
        if matches!(
            self,
            Self::DistilBert | Self::Camembert | Self::XlmRobertaXl | Self::RobertaPreLayerNorm
        ) {
            gelu_exact
        } else {
            tanh_gelu
        }
    }

    pub(super) fn reference(
        self,
        weights: &Weights,
        ids: &[i64],
        types: &[i64],
        keep: &[i64],
        pad_positions: &[usize],
    ) -> Vec<f32> {
        let distil = matches!(self, Self::DistilBert);
        reference_encoder_with_layout(
            weights,
            ids,
            (!distil).then_some(types),
            self.padding_offset().then_some(pad_positions),
            keep,
            if distil { 1e-12 } else { EPSILON },
            (
                self.encoder_activation(),
                self.pre_residual_norm(),
                self.has_embedding_norm(),
            ),
        )
    }

    pub(super) fn config(self, tied: bool) -> Value {
        let mut cfg = config(true);
        match self {
            Self::Bert => {}
            Self::MegatronBert => {
                cfg["model_type"] = json!("megatron-bert");
                cfg["architectures"] = json!(["MegatronBertForMaskedLM"]);
                cfg["position_embedding_type"] = json!("absolute");
                cfg["tokenizer_type"] = json!("BertWordPieceCase");
            }
            Self::DistilBert => {
                cfg = json!({
                    "model_type":"distilbert","architectures":["DistilBertForMaskedLM"],
                    "dim":HIDDEN, "hidden_dim":INTERMEDIATE, "n_layers":LAYERS,
                    "n_heads":super::HEADS, "vocab_size":VOCAB,
                    "max_position_embeddings":POSITIONS, "activation":"gelu", "torch_dtype":"float32"
                });
            }
            Self::Roberta
            | Self::XlmRoberta
            | Self::XlmRobertaXl
            | Self::Camembert
            | Self::RobertaPreLayerNorm
            | Self::Data2VecText => {
                let (model, class) = match self {
                    Self::Roberta => ("roberta", "RobertaForMaskedLM"),
                    Self::XlmRoberta => ("xlm-roberta", "XLMRobertaForMaskedLM"),
                    Self::XlmRobertaXl => ("xlm-roberta-xl", "XLMRobertaXLForMaskedLM"),
                    Self::RobertaPreLayerNorm => {
                        ("roberta-prelayernorm", "RobertaPreLayerNormForMaskedLM")
                    }
                    Self::Camembert => ("camembert", "CamembertForMaskedLM"),
                    Self::Data2VecText => ("data2vec-text", "Data2VecTextForMaskedLM"),
                    _ => unreachable!(),
                };
                cfg["model_type"] = json!(model);
                cfg["architectures"] = json!([class]);
                cfg["pad_token_id"] = json!(1);
                if matches!(self, Self::Camembert) {
                    cfg["type_vocab_size"] = json!(1);
                    cfg["output_past"] = json!(true);
                    cfg["hidden_act"] = json!("gelu");
                }
                if matches!(self, Self::XlmRobertaXl) {
                    cfg["type_vocab_size"] = json!(1);
                    cfg["tokenizer_class"] = json!("XLMRobertaTokenizer");
                    cfg["hidden_act"] = json!("gelu");
                }
                if matches!(self, Self::RobertaPreLayerNorm) {
                    cfg["type_vocab_size"] = json!(1);
                    cfg["position_embedding_type"] = json!("absolute");
                    cfg["hidden_act"] = json!("gelu");
                }
                if matches!(self, Self::Data2VecText) {
                    cfg["mask_token_id"] = json!(4);
                }
            }
        }
        cfg["tie_word_embeddings"] = json!(tied);
        cfg
    }

    pub(super) fn key(self, key: &str) -> Option<String> {
        match self {
            Self::Bert => Some(format!("bert.{key}")),
            Self::MegatronBert => Some(format!(
                "bert.{}",
                key.replace(".attention.output.LayerNorm.", ".attention.ln.")
                    .replace(".output.LayerNorm.", ".ln.")
                    .replace("encoder.LayerNorm.", "encoder.ln.")
            )),
            Self::DistilBert => distilbert_weight_key(key).map(|name| format!("distilbert.{name}")),
            Self::Roberta | Self::XlmRoberta | Self::Camembert => Some(format!("roberta.{key}")),
            Self::Data2VecText => Some(format!("data2vec_text.{key}")),
            Self::XlmRobertaXl => Some(format!(
                "roberta.{}",
                key.replace(
                    ".attention.output.LayerNorm.",
                    ".attention.self_attn_layer_norm."
                )
                .replace(".output.LayerNorm.", ".LayerNorm.")
            )),
            Self::RobertaPreLayerNorm => Some(format!(
                "roberta_prelayernorm.{}",
                key.replace(".attention.output.LayerNorm.", ".attention.LayerNorm.")
                    .replace(".output.LayerNorm.", ".intermediate.LayerNorm.")
                    .replace("encoder.LayerNorm.", "LayerNorm.")
            )),
        }
    }

    fn head(
        self,
    ) -> (
        &'static str,
        &'static str,
        &'static str,
        &'static [&'static str],
    ) {
        match self {
            Self::Bert | Self::MegatronBert => (
                "cls.predictions.transform.dense",
                "cls.predictions.transform.LayerNorm",
                "cls.predictions.decoder.weight",
                &["cls.predictions.bias", "cls.predictions.decoder.bias"],
            ),
            Self::DistilBert => (
                "vocab_transform",
                "vocab_layer_norm",
                "vocab_projector.weight",
                &["vocab_projector.bias"],
            ),
            Self::Roberta
            | Self::XlmRoberta
            | Self::XlmRobertaXl
            | Self::Camembert
            | Self::RobertaPreLayerNorm
            | Self::Data2VecText => (
                "lm_head.dense",
                "lm_head.layer_norm",
                "lm_head.decoder.weight",
                &["lm_head.bias", "lm_head.decoder.bias"],
            ),
        }
    }
}

struct HeadWeights {
    transform: [f32; HIDDEN * HIDDEN],
    transform_bias: [f32; HIDDEN],
    norm: [f32; HIDDEN],
    norm_bias: [f32; HIDDEN],
    decoder: [f32; VOCAB * HIDDEN],
    logits_bias: [f32; VOCAB],
}

impl HeadWeights {
    fn new() -> Self {
        Self {
            transform: std::array::from_fn(|i| ((i * 13 + 1) % 17) as f32 * 0.06 - 0.3),
            transform_bias: [0.2, -0.07, 0.09, -0.16],
            norm: [0.8, 1.13, 1.3, 0.7],
            norm_bias: [-0.1, 0.06, 0.11, 0.2],
            decoder: std::array::from_fn(|i| ((i * 11 + 3) % 19) as f32 * 0.05 - 0.29),
            logits_bias: [0.15, 0.09, -0.05, 0.1, -0.17],
        }
    }

    fn write(
        &self,
        root: &Path,
        weights: &Weights,
        family: Family,
        tied: bool,
        explicit_tied: bool,
        bad_alias: bool,
    ) {
        let (transform, norm, decoder, bias) = family.head();
        let names = [
            format!("{transform}.weight"),
            format!("{transform}.bias"),
            format!("{norm}.weight"),
            format!("{norm}.bias"),
        ];
        let mut extras: Vec<(&str, &[usize], &[f32])> = vec![
            (&names[0], &[HIDDEN, HIDDEN], &self.transform),
            (&names[1], &[HIDDEN], &self.transform_bias),
            (&names[2], &[HIDDEN], &self.norm),
            (&names[3], &[HIDDEN], &self.norm_bias),
        ];
        let embedding = &weights["embeddings.word_embeddings.weight"].values;
        if !tied || explicit_tied {
            let weight = if tied && !bad_alias {
                embedding
            } else {
                &self.decoder[..]
            };
            extras.push((decoder, &[VOCAB, HIDDEN], weight));
        }
        for &alias in bias {
            extras.push((alias, &[VOCAB], &self.logits_bias));
        }
        let positions: Vec<_> = (0..POSITIONS as i64).collect();
        let legacy_positions = match family {
            Family::RobertaPreLayerNorm => Some("roberta_prelayernorm.embeddings.position_ids"),
            Family::MegatronBert => Some("bert.embeddings.position_ids"),
            _ => None,
        };
        write_mapped_checkpoint_with_positions(
            root,
            weights,
            &family.config(tied),
            |key| family.key(key),
            &extras,
            legacy_positions.map(|name| (name, positions.as_slice())),
        );
    }

    fn reference(
        &self,
        x: &[f32],
        embedding: &[f32],
        tied: bool,
        epsilon: f32,
        activation: fn(f32) -> f32,
    ) -> Vec<f32> {
        let linear = |matrix: &[f32], bias: &[f32], x: &[f32]| {
            matrix
                .chunks_exact(HIDDEN)
                .zip(bias)
                .map(|(row, &b)| row.iter().zip(x).map(|(w, x)| w * x).sum::<f32>() + b)
                .collect::<Vec<_>>()
        };
        let mut hidden = linear(&self.transform, &self.transform_bias, x);
        for value in &mut hidden {
            *value = activation(*value);
        }
        let mean = hidden.iter().sum::<f32>() / HIDDEN as f32;
        let variance = hidden
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f32>()
            / HIDDEN as f32;
        for (i, value) in hidden.iter_mut().enumerate() {
            *value =
                (*value - mean) / (variance + epsilon).sqrt() * self.norm[i] + self.norm_bias[i];
        }
        let decoder = if tied { embedding } else { &self.decoder[..] };
        linear(decoder, &self.logits_bias, &hidden)
    }
}

#[test]
fn masked_lm_exports_logits_with_original_tied_or_independent_decoders() {
    let head = HeadWeights::new();
    let ids = [2, 1, 3];
    let pad_positions = [2, 1, 3];
    for (family, tied, explicit_tied) in [
        (Family::Bert, true, true),
        (Family::MegatronBert, true, false),
        (Family::DistilBert, true, false),
        (Family::Roberta, false, false),
        (Family::XlmRoberta, true, false),
        (Family::XlmRobertaXl, true, false),
        (Family::RobertaPreLayerNorm, true, false),
        (Family::Camembert, true, false),
        (Family::Data2VecText, true, false),
    ] {
        let mask = if matches!(family, Family::Data2VecText) {
            [0, 1, 1]
        } else {
            [1, 0, 1]
        };
        let weights = family.fixture();
        let types = family.segment_ids();
        let root = tempfile::tempdir().unwrap();
        head.write(root.path(), &weights, family, tied, explicit_tied, false);
        let imported =
            import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
                .unwrap_or_else(|error| panic!("{error:#}"));
        let (_, _, decoder, bias) = family.head();
        assert_eq!(imported.model.output_name, "logits");
        assert_eq!(imported.model.output_vocab, Some(VOCAB));
        assert!(!imported.model.is_diffusion);
        assert_eq!(imported.weights.named_initializer(decoder).is_none(), tied);
        let bias_weight = imported.weights.named_initializer(bias[0]).unwrap();
        assert_eq!(
            imported.weights.bytes(bias_weight.weight()).unwrap(),
            head.logits_bias
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        );
        for name in &bias[1..] {
            assert!(imported.weights.named_initializer(name).is_none());
        }
        let distil = matches!(family, Family::DistilBert);
        let eps = if distil { 1e-12 } else { EPSILON };
        let hidden = family.reference(&weights, &ids, &types, &mask, &pad_positions);
        let reference: Vec<_> = hidden
            .chunks_exact(HIDDEN)
            .flat_map(|x| {
                head.reference(
                    x,
                    &weights["embeddings.word_embeddings.weight"].values,
                    tied,
                    eps,
                    if matches!(family, Family::Bert | Family::MegatronBert) {
                        tanh_gelu
                    } else {
                        gelu_exact
                    },
                )
            })
            .collect();
        let graph = imported.model.graph;
        assert_eq!(graph.opset_import(""), Some(29));
        assert!(
            graph
                .nodes()
                .iter()
                .all(|(_, node)| node.is_default_domain())
        );
        let ids = Tensor::from_i64(&[1, 3], &ids).unwrap();
        let mask = Tensor::from_i64(&[1, 3], &mask).unwrap();
        let types = Tensor::from_i64(&[1, 3], &types).unwrap();
        let mut inputs = vec![("input_ids", &ids), ("attention_mask", &mask)];
        if !distil {
            inputs.push(("token_type_ids", &types));
        }
        for optimization in ["none", "all"] {
            let mut session = InferenceSession::builder()
                .model_graph(graph.clone(), imported.weights.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", optimization)
                .build()
                .unwrap();
            let outputs = session.run(&inputs).unwrap();
            assert_eq!(outputs.len(), 1);
            assert_eq!(outputs[0].dtype, DataType::Float32);
            assert_eq!(outputs[0].shape, [1, 3, VOCAB]);
            for (index, (got, want)) in outputs[0]
                .to_vec_f32()
                .into_iter()
                .zip(&reference)
                .enumerate()
            {
                assert!(
                    got.is_finite() && (got - want).abs() < 0.00015,
                    "{optimization} logits[{index}]: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn masked_lm_rejects_conflicting_decoder_alias_and_base_model_task() {
    let root = tempfile::tempdir().unwrap();
    let weights = weights();
    let head = HeadWeights::new();
    head.write(root.path(), &weights, Family::Bert, true, true, true);
    let error =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("explicit tied decoder must agree with embedding bytes");
    assert!(format!("{error:#}").contains("differs from"));
    super::write_checkpoint(root.path(), &weights, false, &config(false));
    let error =
        import_masked_lm_checkpoint(root.path(), Arc::new(Admission), ImportOptions::default())
            .err()
            .expect("base encoder is not a masked-language model");
    assert!(format!("{error:#}").contains("not declared as a masked-language checkpoint"));
}
