use super::PARENT_TYPE;
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    open_checkpoint_weights, read_checkpoint_metadata, resolver,
};
use anyhow::{Context, Result, bail, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::axial_vision_encoder::{AxialVisionBlock, AxialVisionEncoder},
    nn::{Activation, Linear, RmsNorm},
};
use serde::Deserialize;
use std::{num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
struct Parent {
    architectures: Option<Vec<String>>,
    vision_config: Vision,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct Vision {
    model_type: String,
    hidden_size: NonZeroUsize,
    intermediate_size: NonZeroUsize,
    num_hidden_layers: NonZeroUsize,
    num_attention_heads: NonZeroUsize,
    num_key_value_heads: NonZeroUsize,
    head_dim: NonZeroUsize,
    hidden_activation: Option<String>,
    rms_norm_eps: Option<f32>,
    rope_parameters: Option<Rope>,
    use_clipped_linears: Option<bool>,
    attention_bias: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_type: VisionRope,
    rope_theta: f64,
}

#[derive(Deserialize)]
enum VisionRope {
    #[serde(rename = "axial", alias = "default")]
    Axial,
}

const FIRST_NORM: &str = "layers.0.input_layernorm.weight";

pub struct ImportedEmbeddingGemma2VisionEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub hidden_size: NonZeroUsize,
    heads: NonZeroUsize,
}

impl ImportedEmbeddingGemma2VisionEncoder {
    /// Check geometry, padding and the dense attention size before dispatch.
    pub fn validate_inputs(
        &self,
        shape: [usize; 3],
        xy: &[[i64; 2]],
        max_attention_elements: usize,
    ) -> Result<()> {
        let [batch, patches, hidden] = shape;
        ensure!(
            batch != 0
                && patches != 0
                && hidden == self.hidden_size.get()
                && batch.checked_mul(patches) == Some(xy.len()),
            "EmbeddingGemma 2 vision encoder requires nonempty [batch, patches, {}] embeddings and matching XY coordinates, got {shape:?}",
            self.hidden_size
        );
        ensure!(
            xy.len()
                .checked_mul(patches)
                .and_then(|n| n.checked_mul(self.heads.get()))
                .is_some_and(|n| n <= max_attention_elements),
            "EmbeddingGemma 2 dense vision attention exceeds the {max_attention_elements}-element budget; split the batch"
        );
        for (i, image) in xy.chunks_exact(patches).enumerate() {
            ensure!(
                image
                    .iter()
                    .all(|&p| p == [-1, -1] || p.into_iter().all(|n| n >= 0))
                    && image.iter().any(|&p| p != [-1, -1]),
                "EmbeddingGemma 2 image {i} needs at least one valid patch and only nonnegative XY or [-1, -1] padding"
            );
        }
        Ok(())
    }
}

/// Import the axial transformer between the patch stem and spatial pooling.
/// Pass `patch_embeddings` in checkpoint precision and the original Int64
/// `pixel_position_ids`. Validate shapes and attention budget before running.
pub fn import_embedding_gemma2_vision_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedEmbeddingGemma2VisionEncoder> {
    ensure!(
        options.context_limit.is_none(),
        "EmbeddingGemma 2 vision encoder does not take a text context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (encoder, _) = bind_encoder(&bytes, &source)?;
    let graph = encoder
        .build(options.graph_limits)
        .context("build the EmbeddingGemma 2 axial vision encoder with standard ONNX opset 29")?;
    let (artifact, weights) = bind_component(
        "embedding_gemma2_vision_encoder",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedEmbeddingGemma2VisionEncoder {
        graph: artifact.into_parts().0,
        weights,
        dtype: encoder.dtype,
        hidden_size: encoder.hidden,
        heads: encoder.heads,
    })
}

pub(super) fn bind_encoder(
    bytes: &[u8],
    source: &crate::AdmittedSafeTensors,
) -> Result<(AxialVisionEncoder, &'static str)> {
    ensure!(
        resolver::checkpoint_identity(bytes)?.model_type == PARENT_TYPE,
        "EmbeddingGemma 2 vision encoder requires the original parent config"
    );
    let parent: Parent = serde_json::from_slice(bytes)
        .context("read the original EmbeddingGemma 2 vision encoder config")?;
    let v = parent.vision_config;
    ensure!(
        parent
            .architectures
            .as_deref()
            .is_none_or(|a| a == ["EmbeddingGemma2Model"])
            && v.model_type == "gemma4_vision"
            && v.rope_parameters.is_some(),
        "EmbeddingGemma 2 vision encoder requires an original Gemma 4 vision config with axial RoPE parameters"
    );
    let declared = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?.or(
        declared_dtype(parent.dtype.as_deref(), parent.torch_dtype.as_deref())?,
    );
    let mut found = ["vision_tower.encoder.", "model.vision_tower.encoder."]
        .into_iter()
        .filter(|p| {
            source
                .tensors()
                .any(|(key, _)| key == format!("{p}{FIRST_NORM}"))
        });
    let (Some(prefix), None) = (found.next(), found.next()) else {
        bail!("EmbeddingGemma 2 needs one original vision encoder namespace");
    };
    Ok((v.bind(source, prefix, declared)?, prefix))
}

impl Vision {
    pub(crate) fn bind(
        &self,
        source: &crate::AdmittedSafeTensors,
        prefix: &str,
        declared: Option<DataType>,
    ) -> Result<AxialVisionEncoder> {
        let v = self;
        let heads = v.num_attention_heads.get();
        let kv_heads = v.num_key_value_heads.get();
        let head = v.head_dim.get();
        let hidden = v.hidden_size.get();
        let inner = v.intermediate_size.get();
        let count = v.num_hidden_layers.get();
        let epsilon = v.rms_norm_eps.unwrap_or(1e-6);
        ensure!(
            v.attention_bias != Some(true),
            "Gemma 4 vision encoder requires biasless projections; use a checkpoint with attention_bias=false"
        );
        let theta = match &v.rope_parameters {
            // Gemma 4 vision before the axial rename used the same per-axis frequencies.
            Some(Rope {
                rope_type: VisionRope::Axial,
                rope_theta,
            }) => *rope_theta,
            None => 100.,
        };
        ensure!(
            count <= 512
                && heads.is_multiple_of(kv_heads)
                && head.is_multiple_of(4)
                && [hidden, inner]
                    .into_iter()
                    .all(|n| i64::try_from(n).is_ok())
                && theta.is_finite()
                && theta > 0.
                && epsilon.is_finite()
                && epsilon > 0.,
            "Gemma 4 vision encoder has invalid layer count, head geometry, axial RoPE, or RMS epsilon"
        );
        let q = heads
            .checked_mul(head)
            .filter(|&w| i64::try_from(w).is_ok())
            .context("EmbeddingGemma 2 query projection width exceeds Int64")?;
        let kv = kv_heads * head;
        let activation = match v
            .hidden_activation
            .as_deref()
            .unwrap_or("gelu_pytorch_tanh")
        {
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "gelu" => Activation::GeluErf,
            a => bail!(
                "EmbeddingGemma 2 vision encoder does not support activation {a:?}; supply the original GELU config"
            ),
        };
        let mut r = Roles::in_namespace(source, prefix, FIRST_NORM, declared)?;
        let dtype = r.dtype;
        let mut blocks = Vec::with_capacity(count);
        for i in 0..count {
            let linear = |r: &mut Roles<'_>, role, out, inp| -> Result<Linear> {
                let stem = format!("layers.{i}.{role}");
                let linear = Linear::new(
                    r.take_parameter(&format!("{stem}.linear.weight"), &[out, inp])?,
                    None,
                    dtype,
                )?;
                if v.use_clipped_linears == Some(true) {
                    Ok(linear.with_bounds([
                        r.take_parameter(&format!("{stem}.input_min"), &[])?,
                        r.take_parameter(&format!("{stem}.input_max"), &[])?,
                        r.take_parameter(&format!("{stem}.output_min"), &[])?,
                        r.take_parameter(&format!("{stem}.output_max"), &[])?,
                    ]))
                } else {
                    Ok(linear)
                }
            };
            let norm = |r: &mut Roles<'_>, role, width| -> Result<RmsNorm> {
                Ok(RmsNorm::new(
                    r.take_parameter(&format!("layers.{i}.{role}.weight"), &[width])?,
                    epsilon,
                    DataType::Float32,
                )?)
            };
            blocks.push(AxialVisionBlock {
                attention_norm: norm(&mut r, "input_layernorm", hidden)?,
                query: linear(&mut r, "self_attn.q_proj", q, hidden)?,
                key: linear(&mut r, "self_attn.k_proj", kv, hidden)?,
                value: linear(&mut r, "self_attn.v_proj", kv, hidden)?,
                query_norm: norm(&mut r, "self_attn.q_norm", head)?,
                key_norm: norm(&mut r, "self_attn.k_norm", head)?,
                attention_out: linear(&mut r, "self_attn.o_proj", hidden, q)?,
                post_attention_norm: norm(&mut r, "post_attention_layernorm", hidden)?,
                feed_forward_norm: norm(&mut r, "pre_feedforward_layernorm", hidden)?,
                gate: linear(&mut r, "mlp.gate_proj", inner, hidden)?,
                up: linear(&mut r, "mlp.up_proj", inner, hidden)?,
                down: linear(&mut r, "mlp.down_proj", hidden, inner)?,
                post_feed_forward_norm: norm(&mut r, "post_feedforward_layernorm", hidden)?,
            });
        }
        ensure!(
            r.source.is_empty(),
            "unexpected Gemma 4 vision tensor under {prefix}: {:?}",
            r.source.keys().next()
        );
        Ok(AxialVisionEncoder {
            hidden: v.hidden_size,
            heads: v.num_attention_heads,
            kv_heads: v.num_key_value_heads,
            head_width: v.head_dim,
            theta,
            epsilon,
            dtype,
            activation,
            blocks,
        })
    }
}
