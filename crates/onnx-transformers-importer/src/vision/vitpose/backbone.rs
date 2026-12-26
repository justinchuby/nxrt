use super::{BackboneConfig, ImageGeometry, WEIGHT, read_backbone_config};
use crate::{
    ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights,
    vision::{numbered_backbone_stages, select_backbone_stages},
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::{
        clip::{AttentionWeights, NormKind, NormWeights},
        patch_token_encoder::{Attention, Block},
        tapped_patch_encoder::{TappedPatchBlock, TappedPatchEncoder},
    },
    nn::Activation,
};
use std::{path::Path, sync::Arc};

pub struct ImportedVitPoseBackbone {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
    pub patch_grid: [usize; 2],
    /// Stage zero is the patch stem, stage one the first transformer block.
    pub stages: Vec<usize>,
    /// If present, feed one Int64 `dataset_index` per image.
    pub dataset_experts: Option<usize>,
}

/// Import normalized feature taps from a standalone or nested ViTPose backbone.
/// Feed prepared Float32 NCHW `pixel_values` at `image_shape`.
pub fn import_vitpose_backbone_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedVitPoseBackbone> {
    let (config, namespace) = read_backbone_config(directory, options)?;
    let image = config.image_geometry()?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let roles = Roles::in_namespace(&source, namespace, WEIGHT, Some(DataType::Float32))?;
    let encoder = config.bind_encoder(&image, roles)?;
    let graph = encoder
        .build(options.graph_limits)
        .context("build the ViTPose backbone feature taps")?;
    let (artifact, weights) = bind_component(
        "vitpose_backbone",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedVitPoseBackbone {
        graph: artifact.into_parts().0,
        weights,
        image_shape: image.shape,
        patch_grid: image.grid.grid_shape(),
        dataset_experts: encoder.dataset_experts(),
        stages: encoder.taps,
    })
}

impl BackboneConfig {
    pub(super) fn bind_encoder(
        &self,
        image: &ImageGeometry,
        mut roles: Roles<'_>,
    ) -> Result<TappedPatchEncoder> {
        let depth = self.num_hidden_layers.unwrap_or(12);
        ensure!(
            (1..=512).contains(&depth),
            "ViTPose num_hidden_layers={depth} must be in the supported range 1..=512"
        );
        let experts = self.num_experts.unwrap_or(1);
        ensure!(
            (1..=128).contains(&experts),
            "ViTPose num_experts={experts} must be in the supported range 1..=128"
        );
        let names = numbered_backbone_stages(depth + 1);
        ensure!(
            self.stage_names
                .as_ref()
                .is_none_or(|stages| stages == &names),
            "ViTPose stage_names do not match stem and stage1..stage{depth}; restore the original backbone config"
        );
        let taps = select_backbone_stages(
            "ViTPose",
            &names,
            self.out_features.as_deref(),
            self.out_indices.as_deref(),
        )?;
        let width = image.hidden;
        let tail = if experts > 1 {
            self.part_features.unwrap_or(256)
        } else {
            0
        };
        ensure!(
            experts == 1 || (tail > 0 && tail < width),
            "ViTPose+ part_features={tail} must be positive and smaller than hidden_size={width}"
        );
        let heads = self.num_attention_heads.unwrap_or(12);
        ensure!(
            heads > 0 && width.is_multiple_of(heads),
            "ViTPose num_attention_heads={heads} must be positive and divide hidden_size={width}"
        );
        let ratio = self.mlp_ratio.unwrap_or(4);
        let inner = width.checked_mul(ratio).filter(|&n| n > 0 && i64::try_from(n).is_ok())
            .with_context(|| format!("ViTPose hidden_size={width} times mlp_ratio={ratio} must be a positive ONNX Int64 dimension"))?;
        ensure!(
            tail <= inner,
            "ViTPose+ part_features={tail} exceeds MLP expansion width {inner}"
        );
        let epsilon = self.layer_norm_eps.unwrap_or(1e-12);
        ensure!(
            epsilon.is_finite() && epsilon > 0.,
            "ViTPose layer_norm_eps={epsilon} must be finite and positive"
        );
        let activation = match self.hidden_act.as_deref().unwrap_or("gelu") {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            "silu" | "swish" => Activation::Silu,
            other => anyhow::bail!(
                "ViTPose hidden_act={other:?} is unsupported; use the original checkpoint with GELU, ReLU, or SiLU"
            ),
        };
        let qkv_bias = self.qkv_bias.unwrap_or(true);
        let stem = image.bind(&mut roles)?;
        let norm = bind_norm(&mut roles, "layernorm", width)?;
        let count = *taps
            .last()
            .context("ViTPose requires at least one feature stage")?;
        let blocks = (0..count).map(|i| {
            let stem = format!("encoder.layer.{i}");
            let mut project = |name| {
                let role = format!("{stem}.attention.attention.{name}");
                ensure!(qkv_bias || !roles.source.contains_key(format!("{role}.bias").as_str()),
                    "ViTPose qkv_bias=false conflicts with {role}.bias; restore the original config");
                roles.linear(&role,width,width,qkv_bias)
            };
            let qkv = AttentionWeights::Separate {
                query: project("query")?, key: project("key")?, value: project("value")?,
            };
            let tails = if experts > 1 {
                (0..experts).map(|expert| {
                    roles.linear(&format!("{stem}.mlp.experts.{expert}"),tail,inner,true)
                }).collect::<Result<_>>()?
            } else {
                Vec::new()
            };
            Ok(TappedPatchBlock { tails, block: Block {
                attention_norm: bind_norm(&mut roles,&format!("{stem}.layernorm_before"),width)?,
                attention: Attention { qkv,
                    output: roles.linear(&format!("{stem}.attention.output.dense"),width,width,true)?,
                },
                mlp_norm: bind_norm(&mut roles,&format!("{stem}.layernorm_after"),width)?,
                up: roles.linear(&format!("{stem}.mlp.fc1"),inner,width,true)?,
                down: roles.linear(&format!("{stem}.mlp.fc2"),width - tail,inner,true)?,
                activation,
            }})
        }).collect::<Result<_>>()?;
        Ok(TappedPatchEncoder {
            stem,
            heads,
            width,
            epsilon,
            norm,
            blocks,
            taps,
            tensors: roles.bindings,
        })
    }
}

fn bind_norm(roles: &mut Roles<'_>, name: &str, width: usize) -> Result<NormWeights> {
    Ok(NormWeights {
        scale: roles.take(&format!("{name}.weight"), &[width])?,
        bias: Some(roles.take(&format!("{name}.bias"), &[width])?),
        kind: NormKind::LayerNorm,
    })
}
