use super::{
    Config, PARENT_VISION, Vision, affine, bind_merger, bind_stem, merger_keys,
    open_vision_weights, patch_key, patch_shape,
};
use crate::{
    CONFIG, ComponentArtifact, ImportOptions, Roles, bind_component, config::declared_dtype,
    read_checkpoint_metadata, resolver::checkpoint_identity,
};
use anyhow::{Context, Result, ensure};
use nxrt_ir::{DataType, Graph};
use nxrt_loader::WeightStore;
use nxrt_memory_api::source_mapping::ExternalMappingAdmission;
use nxrt_mobius::{
    models::grid_rotary_vision::{
        AxialRmsNorm, GatedVisionMlp, GridRotaryLayout,
        segmented::{SegmentedAxialBlock, SegmentedAxialTower},
    },
    nn::Activation,
};
use serde::Deserialize;
use std::{collections::BTreeSet, num::NonZeroUsize, path::Path, sync::Arc};

const ROLES: [&str; 12] = [
    "norm1.weight",
    "norm2.weight",
    "attn.qkv.weight",
    "attn.qkv.bias",
    "attn.proj.weight",
    "attn.proj.bias",
    "mlp.gate_proj.weight",
    "mlp.gate_proj.bias",
    "mlp.up_proj.weight",
    "mlp.up_proj.bias",
    "mlp.down_proj.weight",
    "mlp.down_proj.bias",
];

#[derive(Deserialize)]
pub(super) struct TowerConfig {
    #[serde(alias = "num_hidden_layers")]
    depth: Option<NonZeroUsize>,
    #[serde(alias = "num_attention_heads")]
    num_heads: Option<NonZeroUsize>,
    num_key_value_heads: Option<NonZeroUsize>,
    intermediate_size: Option<NonZeroUsize>,
    head_dim: Option<NonZeroUsize>,
    hidden_act: Option<String>,
    window_size: Option<NonZeroUsize>,
    fullatt_block_indexes: Option<Vec<usize>>,
    rope_parameters: Option<Rope>,
    rope_theta: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    rope_theta: Option<f64>,
    rope_type: Option<String>,
}

#[derive(Deserialize)]
struct StandaloneConfig {
    architectures: Option<Vec<String>>,
    #[serde(flatten)]
    vision: Vision,
}

pub struct ImportedExaone45Vision {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    pub patch_shape: [usize; 4],
    layout: GridRotaryLayout,
    window_blocks: usize,
}

/// Window-order metadata derived from processor `grid_thw`, not from image data.
pub struct Exaone45VisionInputs {
    pub patch_order: Vec<i64>,
    pub position_yx: Vec<[i64; 2]>,
    pub frame_ids: Vec<i64>,
    pub window_ids: Vec<i64>,
    pub merged_source_order: Vec<i64>,
}

impl ImportedExaone45Vision {
    /// Derive graph inputs and cap one dense score tensor before allocating metadata.
    pub fn prepare_inputs(
        &self,
        patch_shape: [usize; 2],
        grid_thw: &[[i64; 3]],
        max_attention_elements: usize,
    ) -> Result<Exaone45VisionInputs> {
        prepare_inputs(
            self.layout,
            self.window_blocks,
            patch_shape,
            grid_thw,
            max_attention_elements,
        )
    }
}

fn prepare_inputs(
    layout: GridRotaryLayout,
    window: usize,
    patch_shape: [usize; 2],
    grid_thw: &[[i64; 3]],
    budget: usize,
) -> Result<Exaone45VisionInputs> {
    let merged = layout.validate_inputs(patch_shape, grid_thw, usize::MAX)?;
    let rows = patch_shape[0];
    ensure!(
        rows.checked_mul(rows)
            .and_then(|n| n.checked_mul(layout.heads))
            .is_some_and(|n| n <= budget),
        "EXAONE 4.5 dense attention for {rows} patches and {} heads exceeds the {budget}-element budget; split the media batch or reduce its grid",
        layout.heads,
    );
    let mut inputs = Exaone45VisionInputs {
        patch_order: Vec::with_capacity(rows),
        position_yx: Vec::with_capacity(rows),
        frame_ids: Vec::with_capacity(rows),
        window_ids: Vec::with_capacity(rows),
        merged_source_order: vec![0; merged],
    };
    let merge = layout.spatial_merge;
    let area = merge * merge;
    let (mut frame_id, mut window_id, mut base) = (0, 0, 0);
    for &[t, h, w] in grid_thw {
        let bh = h as usize / merge;
        let bw = w as usize / merge;
        for _ in 0..t {
            for y in (0..bh).step_by(window) {
                for x in (0..bw).step_by(window) {
                    for row in y..bh.min(y.saturating_add(window)) {
                        for col in x..bw.min(x.saturating_add(window)) {
                            let block = base + row * bw + col;
                            inputs.merged_source_order[block] =
                                (inputs.patch_order.len() / area) as i64;
                            for dy in 0..merge {
                                for dx in 0..merge {
                                    inputs
                                        .patch_order
                                        .push((block * area + dy * merge + dx) as i64);
                                    inputs.position_yx.push([
                                        (row * merge + dy) as i64,
                                        (col * merge + dx) as i64,
                                    ]);
                                    inputs.frame_ids.push(frame_id);
                                    inputs.window_ids.push(window_id);
                                }
                            }
                        }
                    }
                    window_id += 1;
                }
            }
            base += bh * bw;
            frame_id += 1;
        }
    }
    Ok(inputs)
}

/// Import a standalone EXAONE 4.5 vision tower or the tower in its original parent checkpoint.
/// Pass finite Float32 `pixel_values` in original processor order and metadata
/// from `prepare_inputs`. `last_hidden_state` is window ordered, while
/// `pooler_output` follows original processor block order.
pub fn import_exaone45_vision_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedExaone45Vision> {
    ensure!(
        options.context_limit.is_none(),
        "EXAONE 4.5 vision does not take a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let (v, dtype, prefix) = match checkpoint_identity(&bytes)?.model_type.as_str() {
        "exaone4_5_vision" => {
            let config: StandaloneConfig = serde_json::from_slice(&bytes)
                .context("read standalone EXAONE 4.5 vision configuration")?;
            ensure!(
                config
                    .architectures
                    .as_deref()
                    .is_none_or(|a| a == ["Exaone4_5_VisionModel"]),
                "standalone EXAONE 4.5 vision requires Exaone4_5_VisionModel, got {:?}",
                config.architectures
            );
            let v = config.vision;
            let dtype = declared_dtype(v.dtype.as_deref(), v.torch_dtype.as_deref())?;
            (v, dtype, "")
        }
        _ => {
            let config = Config::read(directory)?;
            let dtype = config.dtype()?;
            (config.vision_config, dtype, PARENT_VISION)
        }
    };
    let v = &v;
    let t = &v.tower;
    let shape = patch_shape(v)?;
    let hidden = v.hidden_size.get();
    let depth = t.depth.map_or(32, NonZeroUsize::get);
    let heads = t.num_heads.map_or(16, NonZeroUsize::get);
    let kv_heads = t.num_key_value_heads.map_or(8, NonZeroUsize::get);
    let inter = t.intermediate_size.map_or(3420, NonZeroUsize::get);
    let head = hidden / heads;
    ensure!(
        depth <= 512
            && hidden.is_multiple_of(heads)
            && heads.is_multiple_of(kv_heads)
            && head > 0
            && head.is_multiple_of(4)
            && t.head_dim.is_none_or(|d| d.get() == head),
        "EXAONE 4.5 vision requires at most 512 layers, compatible query/KV heads, and a head width divisible by four"
    );
    let qkv = (head * kv_heads)
        .checked_mul(2)
        .and_then(|n| n.checked_add(hidden))
        .filter(|&n| i64::try_from(n).is_ok())
        .context("EXAONE 4.5 packed QKV width must fit Int64")?;
    let merge = v.spatial_merge_size.get();
    let window = t.window_size.map_or(112, NonZeroUsize::get) / merge / shape[2];
    ensure!(
        window > 0,
        "EXAONE 4.5 window_size must cover at least one spatial merge block"
    );
    let declared = t
        .fullatt_block_indexes
        .as_deref()
        .unwrap_or(&[7, 15, 23, 31]);
    let full: BTreeSet<_> = declared.iter().copied().collect();
    ensure!(
        full.len() == declared.len() && full.iter().all(|&i| i < depth),
        "EXAONE 4.5 fullatt_block_indexes must be unique valid indices for depth={depth}"
    );
    let theta = t
        .rope_parameters
        .as_ref()
        .and_then(|r| r.rope_theta)
        .or(t.rope_theta)
        .unwrap_or(10_000.);
    ensure!(
        theta.is_finite()
            && theta > 0.
            && t.rope_parameters
                .as_ref()
                .and_then(|r| r.rope_type.as_deref())
                .is_none_or(|r| matches!(r, "axial" | "default")),
        "EXAONE 4.5 vision requires axial RoPE with finite positive rope_theta"
    );
    let activation = match t.hidden_act.as_deref().unwrap_or("silu") {
        "silu" | "swish" => Activation::Silu,
        "gelu" => Activation::GeluErf,
        "gelu_pytorch_tanh" | "gelu_new" => Activation::GeluTanh,
        "relu" => Activation::Relu,
        a => anyhow::bail!(
            "unsupported EXAONE 4.5 vision activation {a:?}; supply the original activation config"
        ),
    };
    let blocks_prefix = format!("{prefix}blocks.");
    let keys: Vec<_> = [patch_key(prefix)]
        .into_iter()
        .chain(merger_keys(prefix))
        .chain((0..depth).flat_map(|i| ROLES.map(|role| format!("{blocks_prefix}{i}.{role}"))))
        .collect();
    let source = open_vision_weights(directory, &keys, admission.clone())?;
    let stem = bind_stem(v, shape, &source, dtype, prefix)?;
    let dtype = stem.dtype();
    let merger = bind_merger(v, &source, Some(dtype), prefix)?;
    let mut roles = Roles::in_namespace(&source, &blocks_prefix, "0.norm1.weight", Some(dtype))?;
    let blocks = (0..depth)
        .map(|i| {
            let key = |r| format!("{i}.{r}");
            Ok(SegmentedAxialBlock {
                attention_norm: AxialRmsNorm {
                    weight: roles.take_parameter(&key("norm1.weight"), &[hidden])?,
                    epsilon: 1e-6,
                },
                qkv: affine(&mut roles, &key("attn.qkv"), qkv, hidden)?,
                attention_out: affine(&mut roles, &key("attn.proj"), hidden, hidden)?,
                ffn_norm: AxialRmsNorm {
                    weight: roles.take_parameter(&key("norm2.weight"), &[hidden])?,
                    epsilon: 1e-6,
                },
                ffn: GatedVisionMlp {
                    gate: affine(&mut roles, &key("mlp.gate_proj"), inter, hidden)?,
                    up: affine(&mut roles, &key("mlp.up_proj"), inter, hidden)?,
                    down: affine(&mut roles, &key("mlp.down_proj"), hidden, inter)?,
                    activation,
                    clamp: None,
                },
                windowed: !full.contains(&i),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        roles.source.is_empty(),
        "unexpected EXAONE 4.5 vision block tensor {:?}; restore the original blocks",
        roles.source.keys().next()
    );
    let layout = GridRotaryLayout {
        patch_width: stem.patch_width(),
        hidden_width: hidden,
        output_width: v.out_hidden_size.get(),
        heads,
        spatial_merge: merge,
    };
    let graph = SegmentedAxialTower {
        stem,
        heads,
        kv_heads,
        theta,
        blocks,
        merger,
    }
    .build(options.graph_limits)
    .context("build EXAONE 4.5 vision with axial rotary and window/frame attention")?;
    let (artifact, weights) = bind_component(
        "exaone45_vision",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedExaone45Vision {
        graph: artifact.into_parts().0,
        weights,
        dtype,
        patch_shape: shape,
        layout,
        window_blocks: window,
    })
}
