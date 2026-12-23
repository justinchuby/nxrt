use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    family_registry::FamilyRegistration, open_checkpoint_weights, read_checkpoint_metadata,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    functional::WeightOrientation,
    models::trajectory_transformer::{TrajectoryLayer, TrajectoryTransformer},
    nn::{Activation, LayerNorm, Linear},
};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

pub(crate) const REGISTRATION: FamilyRegistration = FamilyRegistration::new("decision_transformer")
    .with_explicit_component("import_decision_transformer_checkpoint");

pub struct ImportedDecisionTransformer {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub state_width: usize,
    pub action_width: usize,
    pub max_steps: usize,
    pub max_episode_length: usize,
}

/// Import batch-one, stateless trajectory inference. Supply nonempty Float32 `states`,
/// `actions`, `returns_to_go`, Int64 `timesteps` in `[0, max_episode_length)` and an
/// Int64 binary `attention_mask`; the steps axis is shared and bounded by `max_steps`.
/// Rewards are not consumed.
pub fn import_decision_transformer_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedDecisionTransformer> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    crate::resolver::checkpoint_identity(&bytes)?;
    let config: Config = serde_json::from_slice(&bytes)
        .context("read DecisionTransformer config.json; supply the original dense checkpoint")?;
    let (inner, activation) = config.validate()?;
    let max_steps = options.context_limit.map_or(config.n_positions / 3, |n| {
        n.get().min(config.n_positions / 3)
    });
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let graph = config
        .bind(&source, inner, activation, max_steps)?
        .build(options.graph_limits)
        .context("build opset-29 DecisionTransformer trajectory graph")?;
    let (artifact, weights) = bind_component(
        "decision_transformer",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedDecisionTransformer {
        graph: artifact.into_parts().0,
        weights,
        state_width: config.state_dim,
        action_width: config.act_dim,
        max_steps,
        max_episode_length: config.max_ep_len,
    })
}

#[derive(Deserialize)]
struct Config {
    model_type: String,
    architectures: Option<Vec<String>>,
    state_dim: usize,
    act_dim: usize,
    hidden_size: usize,
    max_ep_len: usize,
    vocab_size: usize,
    #[serde(alias = "max_position_embeddings")]
    n_positions: usize,
    #[serde(alias = "num_hidden_layers")]
    n_layer: usize,
    #[serde(alias = "num_attention_heads")]
    n_head: usize,
    n_inner: Option<usize>,
    action_tanh: Option<bool>,
    activation_function: Option<String>,
    layer_norm_epsilon: Option<f32>,
    scale_attn_weights: Option<bool>,
    scale_attn_by_inverse_layer_idx: Option<bool>,
    add_cross_attention: Option<bool>,
    reorder_and_upcast_attn: Option<bool>,
    output_attentions: Option<bool>,
    output_hidden_states: Option<bool>,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

impl Config {
    fn validate(&self) -> Result<(usize, Activation)> {
        ensure!(
            self.model_type == "decision_transformer"
                && self
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["DecisionTransformerModel"]),
            "expected DecisionTransformerModel config, got model_type={:?}, architectures={:?}",
            self.model_type,
            self.architectures
        );
        ensure!(
            !self.add_cross_attention.unwrap_or(false),
            "DecisionTransformer add_cross_attention=true is unsupported; supply a self-attention-only trajectory checkpoint"
        );
        ensure!(
            self.reorder_and_upcast_attn != Some(true),
            "DecisionTransformer reorder_and_upcast_attn=true is unsupported; supply the original standard-attention checkpoint"
        );
        ensure!(
            self.output_attentions != Some(true) && self.output_hidden_states != Some(true),
            "DecisionTransformer exports final predictions and final hidden states; disable optional encoder diagnostics"
        );
        let inner = match self.n_inner {
            Some(n) => n,
            None => self.hidden_size.checked_mul(4).context(
                "DecisionTransformer inferred n_inner overflows; restore the original hidden_size",
            )?,
        };
        for (field, n) in [
            ("hidden_size", self.hidden_size),
            ("n_inner", inner),
            ("n_head", self.n_head),
            ("n_layer", self.n_layer),
            ("n_positions", self.n_positions),
            ("max_ep_len", self.max_ep_len),
            ("state_dim", self.state_dim),
            ("act_dim", self.act_dim),
            ("vocab_size", self.vocab_size),
        ] {
            ensure!(
                n > 0 && i64::try_from(n).is_ok(),
                "DecisionTransformer {field}={n} must be a positive Int64 dimension"
            );
        }
        ensure!(
            self.hidden_size.is_multiple_of(self.n_head)
                && self.hidden_size <= i64::MAX as usize / 3
                && self.n_layer <= 512
                && self.n_positions >= 3,
            "DecisionTransformer requires hidden_size={} divisible by n_head={} with room for packed QKV, n_layer={} no more than 512, and n_positions={} at least three",
            self.hidden_size,
            self.n_head,
            self.n_layer,
            self.n_positions
        );
        let eps = self.layer_norm_epsilon.unwrap_or(1e-5);
        ensure!(
            eps.is_finite() && eps > 0.,
            "DecisionTransformer layer_norm_epsilon={eps} must be finite and positive"
        );
        let activation = match self.activation_function.as_deref().unwrap_or("relu") {
            "relu" => Activation::Relu,
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "silu" | "swish" => Activation::Silu,
            other => anyhow::bail!(
                "DecisionTransformer activation_function={other:?} is unsupported; use a ReLU, GELU or SiLU checkpoint"
            ),
        };
        Ok((inner, activation))
    }

    fn bind(
        &self,
        source: &AdmittedSafeTensors,
        inner: usize,
        activation: Activation,
        max_steps: usize,
    ) -> Result<TrajectoryTransformer> {
        let dtype = declared_dtype(self.dtype.as_deref(), self.torch_dtype.as_deref())?;
        ensure!(
            dtype == Some(DataType::Float32),
            "DecisionTransformer requires original Float32 weights with an explicit dtype declaration, got {dtype:?}; do not retype the checkpoint"
        );
        ensure!(
            source.tensors().count() <= 16_384,
            "DecisionTransformer checkpoint exceeds 16384 tensors; supply a smaller original model"
        );
        let h = self.hidden_size;
        let mut r = Roles::new(source, "embed_timestep.weight", dtype)?;
        let norm = |r: &mut Roles<'_>, name: &str, eps| -> Result<_> {
            Ok(LayerNorm::new(
                r.take_parameter(&format!("{name}.weight"), &[h])?,
                Some(r.take_parameter(&format!("{name}.bias"), &[h])?),
                eps,
                DataType::Float32,
            )?)
        };
        let row = |r: &mut Roles<'_>, name: &str, output, input| -> Result<_> {
            Ok(Linear::new(
                r.take_parameter(&format!("{name}.weight"), &[output, input])?,
                Some(r.take_parameter(&format!("{name}.bias"), &[output])?),
                DataType::Float32,
            )?)
        };
        let column = |r: &mut Roles<'_>, name: &str, input, output| -> Result<_> {
            Ok(Linear::with_orientation(
                r.take_parameter(&format!("{name}.weight"), &[input, output])?,
                Some(r.take_parameter(&format!("{name}.bias"), &[output])?),
                DataType::Float32,
                WeightOrientation::InputOutput,
            )?)
        };
        // inputs_embeds is always supplied, so word lookup is unreachable in this route.
        r.omit("encoder.wte.weight", &[self.vocab_size, h])?;
        let mut layers = Vec::new();
        let eps = self.layer_norm_epsilon.unwrap_or(1e-5);
        for index in 0..self.n_layer {
            let p = format!("encoder.h.{index}");
            let mut scale = if self.scale_attn_weights.unwrap_or(true) {
                1. / ((h / self.n_head) as f32).sqrt()
            } else {
                1.
            };
            if self.scale_attn_by_inverse_layer_idx.unwrap_or(false) {
                scale /= (index + 1) as f32;
            }
            layers.push(TrajectoryLayer {
                attention_norm: norm(&mut r, &format!("{p}.ln_1"), eps)?,
                qkv: column(&mut r, &format!("{p}.attn.c_attn"), h, 3 * h)?,
                attention_output: column(&mut r, &format!("{p}.attn.c_proj"), h, h)?,
                attention_scale: scale,
                ffn_norm: norm(&mut r, &format!("{p}.ln_2"), eps)?,
                up: column(&mut r, &format!("{p}.mlp.c_fc"), h, inner)?,
                down: column(&mut r, &format!("{p}.mlp.c_proj"), inner, h)?,
            });
        }
        let result = TrajectoryTransformer {
            state_width: self.state_dim,
            action_width: self.act_dim,
            hidden: h,
            heads: self.n_head,
            max_steps,
            timestep_embedding: r.take_parameter("embed_timestep.weight", &[self.max_ep_len, h])?,
            position_embedding: r.take_parameter("encoder.wpe.weight", &[self.n_positions, h])?,
            return_embedding: row(&mut r, "embed_return", h, 1)?,
            state_embedding: row(&mut r, "embed_state", h, self.state_dim)?,
            action_embedding: row(&mut r, "embed_action", h, self.act_dim)?,
            embedding_norm: norm(&mut r, "embed_ln", 1e-5)?,
            layers,
            activation,
            output_norm: norm(&mut r, "encoder.ln_f", eps)?,
            state_head: row(&mut r, "predict_state", self.state_dim, h)?,
            action_head: row(&mut r, "predict_action.0", self.act_dim, h)?,
            return_head: row(&mut r, "predict_return", 1, h)?,
            action_tanh: self.action_tanh.unwrap_or(true),
        };
        ensure!(
            r.source.is_empty(),
            "unexpected DecisionTransformer tensor {:?}; restore the original trajectory checkpoint",
            r.source.keys().next()
        );
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_trajectory_triplets_and_default_feed_forward_width() {
        let bytes = br#"{"model_type":"decision_transformer","state_dim":4,"act_dim":2,"hidden_size":8,"max_ep_len":20,"vocab_size":1,"n_positions":12,"n_layer":1,"n_head":2}"#;
        let mut c: Config = serde_json::from_slice(bytes).unwrap();
        assert_eq!(c.validate().unwrap().0, 32);
        c.n_positions = 2;
        assert!(
            c.validate()
                .unwrap_err()
                .to_string()
                .contains("at least three")
        );
        c.n_positions = 12;
        c.add_cross_attention = Some(true);
        assert!(
            c.validate()
                .unwrap_err()
                .to_string()
                .contains("cross_attention")
        );
    }
}
