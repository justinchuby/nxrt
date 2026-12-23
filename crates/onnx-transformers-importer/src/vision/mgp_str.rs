use super::{Size, layer_norm, vision_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, resolver,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        clip::AttentionWeights,
        patch_scene_text::{PatchSceneText, TokenClassifier},
        patch_token_encoder::{Attention, Block},
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration =
    FamilyRegistration::new("mgp-str").with_explicit_component("import_mgp_str_checkpoint");

#[derive(Deserialize)]
#[serde(default)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    image_size: Size,
    patch_size: Size,
    num_channels: usize,
    hidden_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    max_token_length: usize,
    num_character_labels: usize,
    num_bpe_labels: usize,
    num_wordpiece_labels: usize,
    mlp_ratio: f64,
    qkv_bias: bool,
    distilled: bool,
    layer_norm_eps: f32,
    output_a3_attentions: bool,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            architectures: None,
            image_size: Size::Pair([32, 128]),
            patch_size: Size::Scalar(4),
            num_channels: 3,
            hidden_size: 768,
            num_attention_heads: 12,
            num_hidden_layers: 12,
            max_token_length: 27,
            num_character_labels: 38,
            num_bpe_labels: 50257,
            num_wordpiece_labels: 30522,
            mlp_ratio: 4.0,
            qkv_bias: true,
            distilled: false,
            layer_norm_eps: 1e-5,
            output_a3_attentions: false,
            output_attentions: None,
            output_hidden_states: None,
            dtype: None,
            torch_dtype: None,
        }
    }
}

struct Geometry {
    image: [usize; 2],
    patch: [usize; 2],
    positions: usize,
    mlp: usize,
    qkv: usize,
    vocabularies: [usize; 3],
}

fn pair(size: &Size) -> [usize; 2] {
    match *size {
        Size::Scalar(n) => [n, n],
        Size::Pair(pair) => pair,
    }
}

impl Config {
    fn geometry(&self) -> Result<Geometry> {
        let c = self;
        let image = pair(&c.image_size);
        let patch = pair(&c.patch_size);
        let vocabularies = [
            c.num_character_labels,
            c.num_bpe_labels,
            c.num_wordpiece_labels,
        ];
        let hidden = c.hidden_size;
        ensure!(c.model_type == "mgp-str" && c.architectures.as_deref().is_none_or(|a| matches!(a, [name] if name == "MgpstrForSceneTextRecognition" || name == "MGPSTRModel")), "MGP-STR requires model_type=mgp-str and a scene recognition checkpoint; got {:?} {:?}", c.model_type, c.architectures);
        ensure!(
            !c.distilled
                && c.output_attentions != Some(true)
                && c.output_hidden_states != Some(true),
            "MGP-STR export requires distilled=false, output_attentions=false and output_hidden_states=false; A³ attention outputs use output_a3_attentions"
        );
        ensure!(
            image
                .into_iter()
                .chain(patch)
                .chain(vocabularies)
                .chain([
                    hidden,
                    c.num_channels,
                    c.max_token_length,
                    c.num_attention_heads
                ])
                .all(|n| n > 0 && i64::try_from(n).is_ok())
                && (1..=512).contains(&c.num_hidden_layers)
                && hidden.is_multiple_of(c.num_attention_heads)
                && hidden.is_multiple_of(8),
            "MGP-STR requires positive Int64 geometry and 1–512 layers; hidden_size {hidden} must be divisible by 8 and num_attention_heads {}",
            c.num_attention_heads
        );
        ensure!(
            image[0] >= patch[0] && image[1] >= patch[1],
            "MGP-STR image_size {image:?} must contain at least one patch {patch:?}"
        );
        ensure!(
            c.layer_norm_eps.is_finite() && c.layer_norm_eps > 0.,
            "MGP-STR layer_norm_eps must be finite and positive"
        );
        let positions = (image[0] / patch[0])
            .checked_mul(image[1] / patch[1])
            .and_then(|n| n.checked_add(1))
            .filter(|&n| i64::try_from(n).is_ok())
            .context("MGP-STR patch grid and class token exceed ONNX Int64")?;
        let mlp = hidden as f64 * c.mlp_ratio;
        ensure!(
            mlp.is_finite() && (1.0..i64::MAX as f64).contains(&mlp) && mlp < usize::MAX as f64,
            "MGP-STR mlp_ratio {} yields an invalid intermediate width",
            c.mlp_ratio
        );
        let qkv = hidden
            .checked_mul(3)
            .filter(|&n| i64::try_from(n).is_ok())
            .context("MGP-STR fused QKV width exceeds ONNX Int64")?;
        Ok(Geometry {
            image,
            patch,
            positions,
            mlp: mlp as usize,
            qkv,
            vocabularies,
        })
    }
}

fn bind(c: Config, g: Geometry, source: &AdmittedSafeTensors) -> Result<PatchSceneText> {
    let h = c.hidden_size;
    let [ph, pw] = g.patch;
    let patch = "mgp_str.embeddings.proj";
    let patch_key = format!("{patch}.weight");
    let dtype = declared_dtype(c.dtype.as_deref(), c.torch_dtype.as_deref())?;
    ensure!(
        dtype == Some(DataType::Float32),
        "MGP-STR needs explicitly declared original Float32 weights, got {dtype:?}; do not retype checkpoint tensors"
    );
    let mut r = Roles::new(source, &patch_key, dtype)?;
    let patch_weight = r.take(&patch_key, &[h, c.num_channels, ph, pw])?;
    let patch_bias = r.take(&format!("{patch}.bias"), &[h])?;
    let class_token = r.take("mgp_str.embeddings.cls_token", &[1, 1, h])?;
    let positions = r.take("mgp_str.embeddings.pos_embed", &[1, g.positions, h])?;
    let mut blocks = Vec::with_capacity(c.num_hidden_layers);
    for i in 0..c.num_hidden_layers {
        let key = |role: &str| format!("mgp_str.encoder.blocks.{i}.{role}");
        blocks.push(Block {
            attention_norm: layer_norm(&mut r, &key("norm1"), h)?,
            attention: Attention {
                qkv: AttentionWeights::Fused {
                    qkv: r.linear(&key("attn.qkv"), g.qkv, h, c.qkv_bias)?,
                },
                output: r.linear(&key("attn.proj"), h, h, true)?,
            },
            mlp_norm: layer_norm(&mut r, &key("norm2"), h)?,
            up: r.linear(&key("mlp.fc1"), g.mlp, h, true)?,
            down: r.linear(&key("mlp.fc2"), h, g.mlp, true)?,
            activation: Activation::GeluErf,
        });
    }
    let mut classifiers = Vec::with_capacity(3);
    for ((name, logits_port, attention_port), vocabulary) in [
        ("char", "character_logits", "character_attention"),
        ("bpe", "bpe_logits", "bpe_attention"),
        ("wp", "wordpiece_logits", "wordpiece_attention"),
    ]
    .into_iter()
    .zip(g.vocabularies)
    {
        let key = |role: &str| format!("{name}_a3_module.{role}");
        classifiers.push(TokenClassifier {
            logits_port,
            attention_port,
            input_norm: layer_norm(&mut r, &key("token_norm"), h)?,
            selector_grouped: r.take(&key("tokenLearner.0.weight"), &[h, h / 8, 1, 1])?,
            selector: r.take(
                &key("tokenLearner.1.weight"),
                &[c.max_token_length, h, 1, 1],
            )?,
            feature_grouped: r.take(&key("feat.weight"), &[h, h / 8, 1, 1])?,
            output_norm: layer_norm(&mut r, &key("norm"), h)?,
            classifier: r.linear(&format!("{name}_head"), vocabulary, h, true)?,
        });
    }
    ensure!(
        r.source.is_empty(),
        "unexpected MGP-STR parameter {:?}; restore the original scene recognition checkpoint",
        r.source.keys().next()
    );
    Ok(PatchSceneText {
        image: g.image,
        patch: g.patch,
        channels: c.num_channels,
        width: h,
        heads: c.num_attention_heads,
        selector_groups: 8,
        epsilon: c.layer_norm_eps,
        patch_weight,
        patch_bias,
        class_token,
        positions,
        blocks,
        classifiers,
        expose_selector_attention: c.output_a3_attentions,
        tensors: r.bindings,
    })
}

pub struct ImportedMgpStr {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub pixel_dimensions: (usize, usize),
    pub max_token_length: usize,
}

/// Import MGP-STR scene recognition. The three outputs are raw character, BPE,
/// and WordPiece logits, each `[1, max_token_length, vocabulary]`.
pub fn import_mgp_str_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedMgpStr> {
    let bytes = vision_config(directory, options)?;
    resolver::checkpoint_identity(&bytes)?;
    let c: Config = serde_json::from_slice(&bytes)
        .context("read MGP-STR config.json; supply the original scene recognition config")?;
    let g = c.geometry()?;
    let [height, width] = g.image;
    let pixel_dimensions = (width, height);
    let max_token_length = c.max_token_length;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = bind(c, g, &source)?.build(options.graph_limits)?;
    let (artifact, weights) = bind_component(
        "mgp_str",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    let (graph, _) = artifact.into_parts();
    Ok(ImportedMgpStr {
        graph,
        weights,
        pixel_dimensions,
        max_token_length,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_rows_include_the_cls_token_and_only_complete_patches() {
        let c = Config {
            model_type: "mgp-str".into(),
            image_size: Size::Pair([9, 15]),
            patch_size: Size::Pair([2, 4]),
            ..Config::default()
        };
        assert_eq!(c.geometry().unwrap().positions, 13);
    }

    #[test]
    fn rejects_distillation_instead_of_inventing_a_second_prefix() {
        let c = Config {
            model_type: "mgp-str".into(),
            distilled: true,
            ..Config::default()
        };
        assert!(
            c.geometry()
                .err()
                .unwrap()
                .to_string()
                .contains("distilled=false")
        );
    }
}
