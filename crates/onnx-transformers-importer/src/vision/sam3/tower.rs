use super::{Config, read_config};
use crate::{ComponentArtifact, ImportOptions, Roles, bind_component, open_checkpoint_weights};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::{AdmittedSafeTensors, WeightStore};
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::tiled_patch_transformer::{TiledPatchBlock, TiledPatchTransformer},
    nn::{Activation, LayerNorm, Linear, Mlp},
};
use serde::Deserialize;
use std::{collections::BTreeSet, num::NonZeroUsize, path::Path, sync::Arc};

#[derive(Deserialize)]
pub(super) struct TowerConfig {
    num_hidden_layers: Option<NonZeroUsize>,
    num_attention_heads: Option<NonZeroUsize>,
    head_dim: Option<usize>,
    intermediate_size: Option<NonZeroUsize>,
    window_size: Option<NonZeroUsize>,
    global_attn_indexes: Option<Vec<usize>>,
    hidden_act: Option<String>,
    layer_norm_eps: Option<f32>,
    rope_theta: Option<f32>,
    rope_parameters: Option<Axial>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Axial {
    rope_type: Option<String>,
    rope_theta: Option<f32>,
}

pub struct ImportedSam3Vit {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub image_shape: [usize; 3],
    pub patch_grid: [usize; 2],
}

/// Import the original standalone Float32 SAM3 ViT tower at its configured
/// square image resolution. Output `last_hidden_state` contains raster tokens.
pub fn import_sam3_vit_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedSam3Vit> {
    let (config, bytes) = read_config(directory, options)?;
    let c: TowerConfig =
        serde_json::from_slice(&bytes).context("read SAM3 ViT attention geometry")?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let tower = c.bind(&config, &source, "")?;
    let image_shape = tower.stem.image;
    let [_, height, width] = image_shape;
    let p = tower.stem.patch.get();
    let graph = tower
        .build(options.graph_limits)
        .context("build the SAM3 ViT local and global attention tower")?;
    let (artifact, weights) = bind_component(
        "sam3_vit",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedSam3Vit {
        graph: artifact.into_parts().0,
        weights,
        image_shape,
        patch_grid: [height / p, width / p],
    })
}

impl TowerConfig {
    pub(super) fn bind(
        self,
        config: &Config,
        source: &AdmittedSafeTensors,
        namespace: &str,
    ) -> Result<TiledPatchTransformer> {
        let c = self;
        let stem = config.bind_stem(source, namespace)?;
        let image_shape = stem.image;
        let [_, height, width] = image_shape;
        ensure!(
            height == width,
            "SAM3 ViT tower requires a square configured image; use the original checkpoint resolution"
        );
        let hidden = config.hidden_size.map_or(1024, NonZeroUsize::get);
        let depth = c.num_hidden_layers.map_or(32, NonZeroUsize::get);
        ensure!(
            depth <= 512,
            "SAM3 ViT num_hidden_layers={depth} exceeds the 512-layer limit"
        );
        let heads = c
            .num_attention_heads
            .unwrap_or(NonZeroUsize::new(16).unwrap());
        let d = hidden / heads.get();
        ensure!(
            hidden.is_multiple_of(heads.get())
                && d != 0
                && d.is_multiple_of(4)
                && c.head_dim.is_none_or(|n| n == d),
            "SAM3 ViT hidden_size={hidden} and num_attention_heads={heads} need a matching head_dim divisible by four"
        );
        let window = c.window_size.unwrap_or(NonZeroUsize::new(24).unwrap());
        let indexed = c.global_attn_indexes.as_deref().unwrap_or(&[7, 15, 23, 31]);
        let global = indexed.iter().copied().collect::<BTreeSet<_>>();
        ensure!(
            global.len() == indexed.len() && global.iter().all(|&i| i < depth),
            "SAM3 ViT global_attn_indexes must be unique and within the {depth} configured layers"
        );
        let theta = if let Some(r) = c.rope_parameters {
            ensure!(
                r.rope_type.as_deref().is_none_or(|x| x == "axial"),
                "SAM3 ViT requires axial RoPE, got {:?}",
                r.rope_type
            );
            ensure!(
                r.rope_theta.zip(c.rope_theta).is_none_or(|(a, b)| a == b),
                "SAM3 ViT nested and legacy rope_theta values disagree; restore the original config"
            );
            r.rope_theta.or(c.rope_theta)
        } else {
            c.rope_theta
        }
        .unwrap_or(10_000.);
        let inner = c.intermediate_size.map_or(4736, NonZeroUsize::get);
        let epsilon = c.layer_norm_eps.unwrap_or(1e-6);
        let activation = match c.hidden_act.as_deref().unwrap_or("gelu") {
            "gelu" => Activation::GeluErf,
            "gelu_new" | "gelu_pytorch_tanh" => Activation::GeluTanh,
            name => anyhow::bail!(
                "SAM3 ViT hidden_act={name:?} is unsupported; use the original GELU tower"
            ),
        };
        let mut roles = Roles::in_namespace(
            source,
            namespace,
            "layer_norm.weight",
            Some(DataType::Float32),
        )?;
        let input_norm = norm(&mut roles, "layer_norm", hidden, epsilon)?;
        let blocks = (0..depth)
            .map(|i| {
                let stem = format!("layers.{i}");
                Ok(TiledPatchBlock {
                    attention_norm: norm(
                        &mut roles,
                        &format!("{stem}.layer_norm1"),
                        hidden,
                        epsilon,
                    )?,
                    query: linear(
                        &mut roles,
                        &format!("{stem}.attention.q_proj"),
                        hidden,
                        hidden,
                    )?,
                    key: linear(
                        &mut roles,
                        &format!("{stem}.attention.k_proj"),
                        hidden,
                        hidden,
                    )?,
                    value: linear(
                        &mut roles,
                        &format!("{stem}.attention.v_proj"),
                        hidden,
                        hidden,
                    )?,
                    output: linear(
                        &mut roles,
                        &format!("{stem}.attention.o_proj"),
                        hidden,
                        hidden,
                    )?,
                    mlp_norm: norm(&mut roles, &format!("{stem}.layer_norm2"), hidden, epsilon)?,
                    mlp: Mlp::new(
                        linear(&mut roles, &format!("{stem}.mlp.fc1"), inner, hidden)?,
                        linear(&mut roles, &format!("{stem}.mlp.fc2"), hidden, inner)?,
                        activation,
                    )?,
                    windowed: !global.contains(&i),
                })
            })
            .collect::<Result<_>>()?;
        if let Some(role) = roles
            .source
            .keys()
            .find(|k| k.starts_with("layers.") || k.starts_with("layer_norm."))
        {
            anyhow::bail!(
                "unexpected SAM3 ViT tensor {role:?}; restore the weights matching the original tower configuration"
            );
        }
        Ok(TiledPatchTransformer {
            stem,
            input_norm,
            heads,
            window,
            theta,
            blocks,
        })
    }
}

fn linear(roles: &mut Roles<'_>, name: &str, out: usize, input: usize) -> Result<Linear> {
    Ok(Linear::new(
        roles.take_parameter(&format!("{name}.weight"), &[out, input])?,
        Some(roles.take_parameter(&format!("{name}.bias"), &[out])?),
        DataType::Float32,
    )?)
}

fn norm(roles: &mut Roles<'_>, name: &str, width: usize, epsilon: f32) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        roles.take_parameter(&format!("{name}.weight"), &[width])?,
        Some(roles.take_parameter(&format!("{name}.bias"), &[width])?),
        epsilon,
        DataType::Float32,
    )?)
}
