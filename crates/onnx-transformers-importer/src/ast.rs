//! Audio Spectrogram Transformer inference from original SafeTensors.
use crate::{
    CONFIG, ImportOptions, Roles, bind_component,
    config::{declared_dtype, label_rows},
    family_registry::FamilyRegistration,
    open_checkpoint_weights, read_checkpoint_metadata,
    resolver::checkpoint_identity,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        feature_transformer::{FeatureBlock, FeatureTransformer},
        spectrogram_patches::{PooledClassification, SpectrogramPatches},
    },
    nn::{Activation, LayerNorm, Linear},
};
use serde::{Deserialize, de::IgnoredAny};
use std::{collections::BTreeMap, path::Path, sync::Arc};

const MODEL: &str = "audio-spectrogram-transformer";
const CLASSIFIER: &str = "ASTForAudioClassification";
const PATCH: &str = "embeddings.patch_embeddings.projection";

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new(MODEL).with_explicit_component("import_ast_checkpoint");

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum AstTask {
    Features,
    AudioClassification,
}

pub struct ImportedAst {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub input_dtype: DataType,
    pub frames: usize,
    pub mel_bins: usize,
    pub sequence_length: usize,
}

/// Import eval-only AST. Supply preprocessed `[batch, frames, mel_bins]`
/// spectrograms in the declared input dtype. For `masked`, also supply Int64
/// `[batch, sequence_length]` visibility (one/zero), with at least one visible
/// token per row. The sequence starts with CLS and distillation tokens, then
/// patches ordered frequency-major, time-minor. No preprocessing or state is
/// embedded. Features expose `last_hidden_state` and the two-token `pooler_output`;
/// classification exposes raw `logits`.
pub fn import_ast_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    task: AstTask,
    masked: bool,
) -> Result<ImportedAst> {
    ensure!(
        options.context_limit.is_none(),
        "AST uses fixed spectrogram geometry; omit the text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    checkpoint_identity(&bytes)?;
    let config: Config = serde_json::from_slice(&bytes)
        .context("read AST config.json; supply the original dense AST configuration")?;
    let geometry = config.geometry(task)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (definition, head) = config.bind(&source, &geometry, task)?;
    let dtype = definition.encoder.dtype;
    let graph = definition
        .build(options.graph_limits, masked, head.as_ref())
        .context("build standard ONNX AST from the original patch, token and encoder geometry")?;
    let (artifact, weights) = bind_component("spectrogram_transformer", graph, &source, admission)?;
    Ok(ImportedAst {
        graph: artifact.into_parts().0,
        weights,
        input_dtype: dtype,
        frames: config.max_length,
        mel_bins: config.num_mel_bins,
        sequence_length: geometry.positions,
    })
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    head_dim: Option<usize>,
    intermediate_size: usize,
    hidden_act: String,
    layer_norm_eps: f32,
    patch_size: usize,
    qkv_bias: bool,
    frequency_stride: usize,
    time_stride: usize,
    max_length: usize,
    num_mel_bins: usize,
    num_labels: Option<usize>,
    id2label: Option<BTreeMap<usize, String>>,
    label2id: Option<BTreeMap<String, usize>>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
    #[serde(rename = "_name_or_path")]
    _name_or_path: Option<IgnoredAny>,
    #[serde(rename = "attention_probs_dropout_prob")]
    _attention_dropout: Option<IgnoredAny>,
    #[serde(rename = "hidden_dropout_prob")]
    _hidden_dropout: Option<IgnoredAny>,
    #[serde(rename = "initializer_range")]
    _initializer: Option<IgnoredAny>,
    #[serde(rename = "problem_type")]
    _problem_type: Option<IgnoredAny>,
    #[serde(rename = "transformers_version")]
    _transformers_version: Option<IgnoredAny>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            head_dim: None,
            intermediate_size: 3072,
            hidden_act: "gelu".into(),
            layer_norm_eps: 1e-12,
            patch_size: 16,
            qkv_bias: true,
            frequency_stride: 10,
            time_stride: 10,
            max_length: 1024,
            num_mel_bins: 128,
            num_labels: None,
            id2label: None,
            label2id: None,
            dtype: None,
            torch_dtype: None,
            _name_or_path: None,
            _attention_dropout: None,
            _hidden_dropout: None,
            _initializer: None,
            _problem_type: None,
            _transformers_version: None,
        }
    }
}

struct Geometry {
    positions: usize,
    head_width: usize,
    projected: usize,
    activation: Activation,
    strides: [i64; 2],
}

impl Config {
    fn geometry(&self, task: AstTask) -> Result<Geometry> {
        ensure!(
            self.model_type == MODEL,
            "AST requires model_type={MODEL:?}, got {:?}",
            self.model_type
        );
        ensure!(
            self.architectures
                .as_deref()
                .is_none_or(|a| a == ["ASTModel"] || a == [CLASSIFIER]),
            "AST expected ASTModel or {CLASSIFIER}, got {:?}; use the original configuration",
            self.architectures
        );
        ensure!(
            task != AstTask::AudioClassification
                || self
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == [CLASSIFIER]),
            "ASTModel does not contain a classification head; select features or a {CLASSIFIER} checkpoint"
        );
        ensure!(
            ![
                self.hidden_size,
                self.num_attention_heads,
                self.intermediate_size,
                self.patch_size,
                self.frequency_stride,
                self.time_stride
            ]
            .contains(&0)
                && self.patch_size <= self.num_mel_bins
                && self.patch_size <= self.max_length,
            "AST requires positive hidden/head/FFN and patch/stride dimensions and patch_size <= num_mel_bins and max_length"
        );
        ensure!(
            self.num_hidden_layers <= 512,
            "AST num_hidden_layers exceeds the 512-layer import limit"
        );
        let head_width = self
            .head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads);
        let projected = head_width
            .checked_mul(self.num_attention_heads)
            .filter(|&n| n > 0 && i64::try_from(n).is_ok())
            .context(
                "AST num_attention_heads and head_dim must give a positive Int64 projection width",
            )?;
        let f = (self.num_mel_bins - self.patch_size) / self.frequency_stride + 1;
        let t = (self.max_length - self.patch_size) / self.time_stride + 1;
        let positions = f
            .checked_mul(t)
            .and_then(|n| n.checked_add(2))
            .filter(|&n| i64::try_from(n).is_ok())
            .context("AST mel geometry overflows the prefix-inclusive position count")?;
        let activation = match self.hidden_act.as_str() {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            "silu" | "swish" => Activation::Silu,
            other => bail!(
                "AST hidden_act={other:?} is unsupported; supply an original config with a supported activation"
            ),
        };
        Ok(Geometry {
            positions,
            head_width,
            projected,
            activation,
            strides: [
                i64::try_from(self.frequency_stride)
                    .context("AST frequency_stride exceeds Int64")?,
                i64::try_from(self.time_stride).context("AST time_stride exceeds Int64")?,
            ],
        })
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        g: &Geometry,
        task: AstTask,
    ) -> Result<(SpectrogramPatches, Option<PooledClassification>)> {
        let has = |name: &str| source.tensors().any(|(key, _)| key == name);
        let nested = format!("audio_spectrogram_transformer.{PATCH}.weight");
        let root = format!("{PATCH}.weight");
        let prefix = match (has(root.as_str()), has(nested.as_str())) {
            (true, false) => "",
            (false, true) => "audio_spectrogram_transformer.",
            _ => bail!("AST expected exactly one original patch role: {root:?} or {nested:?}"),
        };
        ensure!(
            task != AstTask::AudioClassification || !prefix.is_empty(),
            "AST classification requires the audio_spectrogram_transformer.* backbone and classifier.* checkpoint roles"
        );
        let key = |role: &str| format!("{prefix}{role}");
        let modern = has(&key("layers.0.attention.q_proj.weight"));
        let legacy = has(&key("encoder.layer.0.attention.attention.query.weight"));
        ensure!(
            self.num_hidden_layers == 0 || modern != legacy,
            "AST encoder requires exactly one original layout: layers.* or encoder.layer.*"
        );
        let declared = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        let mut roles = Roles::new(source, &key(&format!("{PATCH}.weight")), declared)?;
        let dtype = roles.dtype;
        let hidden = self.hidden_size;
        let norm = |r: &mut Roles<'_>, stem: &str| -> Result<_> {
            Ok(LayerNorm::new(
                r.take_parameter(&format!("{stem}.weight"), &[hidden])?,
                Some(r.take_parameter(&format!("{stem}.bias"), &[hidden])?),
                self.layer_norm_eps,
                dtype,
            )?)
        };
        let linear = |r: &mut Roles<'_>, stem: &str, output, input, bias: bool| -> Result<_> {
            Ok(Linear::new(
                r.take_parameter(&format!("{stem}.weight"), &[output, input])?,
                bias.then(|| r.take_parameter(&format!("{stem}.bias"), &[output]))
                    .transpose()?,
                dtype,
            )?)
        };
        let mut layers = Vec::new();
        for i in 0..self.num_hidden_layers {
            let layer = if modern {
                key(&format!("layers.{i}"))
            } else {
                key(&format!("encoder.layer.{i}"))
            };
            let path = |name| format!("{layer}.{name}");
            let [q, k, v, out, up, down] = if modern {
                [
                    "attention.q_proj",
                    "attention.k_proj",
                    "attention.v_proj",
                    "attention.o_proj",
                    "mlp.fc1",
                    "mlp.fc2",
                ]
            } else {
                [
                    "attention.attention.query",
                    "attention.attention.key",
                    "attention.attention.value",
                    "attention.output.dense",
                    "intermediate.dense",
                    "output.dense",
                ]
            };
            layers.push(FeatureBlock {
                attention_norm: norm(&mut roles, &path("layernorm_before"))?,
                query: linear(&mut roles, &path(q), g.projected, hidden, self.qkv_bias)?,
                key: linear(&mut roles, &path(k), g.projected, hidden, self.qkv_bias)?,
                value: linear(&mut roles, &path(v), g.projected, hidden, self.qkv_bias)?,
                attention_output: linear(&mut roles, &path(out), hidden, g.projected, true)?,
                ffn_norm: norm(&mut roles, &path("layernorm_after"))?,
                up: linear(&mut roles, &path(up), self.intermediate_size, hidden, true)?,
                down: linear(
                    &mut roles,
                    &path(down),
                    hidden,
                    self.intermediate_size,
                    true,
                )?,
                activation: g.activation,
            });
        }
        let definition = SpectrogramPatches {
            frames: self.max_length,
            bins: self.num_mel_bins,
            strides: g.strides,
            projection: roles.take_parameter(
                &key(&format!("{PATCH}.weight")),
                &[hidden, 1, self.patch_size, self.patch_size],
            )?,
            bias: roles.take_parameter(&key(&format!("{PATCH}.bias")), &[hidden])?,
            prefixes: [
                roles.take_parameter(&key("embeddings.cls_token"), &[1, 1, hidden])?,
                roles.take_parameter(&key("embeddings.distillation_token"), &[1, 1, hidden])?,
            ],
            positions: roles.take_parameter(
                &key("embeddings.position_embeddings"),
                &[1, g.positions, hidden],
            )?,
            encoder: FeatureTransformer {
                heads: self.num_attention_heads,
                head_width: g.head_width,
                dtype,
                layers,
                final_norm: norm(&mut roles, &key("layernorm"))?,
            },
        };
        let head = if task == AstTask::AudioClassification || !prefix.is_empty() {
            let labels = if self.num_labels == Some(0)
                || self.id2label.as_ref().is_some_and(BTreeMap::is_empty)
            {
                ensure!(
                    self.num_labels.is_none_or(|n| n == 0)
                        && self.id2label.as_ref().is_none_or(BTreeMap::is_empty)
                        && self.label2id.as_ref().is_none_or(BTreeMap::is_empty),
                    "AST identity classifier requires consistent zero-label metadata"
                );
                0
            } else {
                label_rows(
                    "AST",
                    self.num_labels,
                    self.id2label.as_ref(),
                    self.label2id.as_ref(),
                )?
            };
            let head = PooledClassification {
                norm: norm(&mut roles, "classifier.layernorm")?,
                projection: (labels > 0)
                    .then(|| linear(&mut roles, "classifier.dense", labels, hidden, true))
                    .transpose()?,
            };
            (task == AstTask::AudioClassification).then_some(head)
        } else {
            None
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected AST checkpoint tensor {:?}; use one original AST revision and matching configuration",
            roles.source.keys().next()
        );
        Ok((definition, head))
    }
}
