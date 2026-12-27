use super::*;
use nxrt_mobius::{
    models::grid_rotary_vision::{
        GridRotaryLayout, frame_encoder::AffineFrameEncoder, segmented::PackedAttentionPrecision,
    },
    nn::LayerNorm,
};

const POST_NORM: &str = "visual_tokenizer.vit.vision_model.post_layernorm.";
pub(super) const POST_KEYS: [&str; 2] = [
    "visual_tokenizer.vit.vision_model.post_layernorm.weight",
    "visual_tokenizer.vit.vision_model.post_layernorm.bias",
];

pub struct ImportedOvis25VisionEncoder {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub dtype: DataType,
    layout: GridRotaryLayout,
    window_blocks: Option<NonZeroUsize>,
}

pub struct Ovis25VisionEncoderInputs {
    pub position_yx: Vec<[i64; 2]>,
    pub frame_ids: Vec<i64>,
    /// Frame-local window labels, present only for windowed profiles.
    pub window_ids: Option<Vec<i64>>,
}

impl ImportedOvis25VisionEncoder {
    /// Derive coordinates and distinct frame IDs in processor merge order.
    /// Cap the largest dense score tensor before allocating the metadata.
    pub fn prepare_inputs(
        &self,
        hidden_shape: [usize; 2],
        grid_thw: &[[i64; 3]],
        max_attention_elements: usize,
    ) -> Result<Ovis25VisionEncoderInputs> {
        prepare_inputs(
            self.layout,
            hidden_shape,
            grid_thw,
            max_attention_elements,
            self.window_blocks,
        )
    }
}

pub(super) fn prepare_inputs(
    layout: GridRotaryLayout,
    hidden_shape: [usize; 2],
    grid_thw: &[[i64; 3]],
    max_attention_elements: usize,
    window_blocks: Option<NonZeroUsize>,
) -> Result<Ovis25VisionEncoderInputs> {
    layout.validate_inputs(hidden_shape, grid_thw, usize::MAX)?;
    let rows = hidden_shape[0];
    ensure!(
        rows.checked_mul(rows)
            .and_then(|n| n.checked_mul(layout.heads))
            .is_some_and(|n| n <= max_attention_elements),
        "Ovis2.5 attention for {rows} patch rows and {} heads exceeds the {max_attention_elements}-element budget; split the batch or reduce its grid",
        layout.heads
    );
    let mut position_yx = Vec::with_capacity(rows);
    let mut frame_ids = Vec::with_capacity(rows);
    let mut window_ids = window_blocks.map(|_| Vec::with_capacity(rows));
    let mut frame = 0;
    for &[t, h, w] in grid_thw {
        let (h, w) = (h as usize, w as usize);
        for _ in 0..t {
            for [y, x] in merge_coordinates(h, w, layout.spatial_merge) {
                position_yx.push([y as i64, x as i64]);
                if let (Some(edge), Some(ids)) = (window_blocks, &mut window_ids) {
                    let edge = edge.get();
                    let merge = layout.spatial_merge;
                    let columns = (w / merge).div_ceil(edge);
                    ids.push(((y / merge / edge) * columns + x / merge / edge) as i64);
                }
            }
            frame_ids.extend(std::iter::repeat_n(frame, h * w));
            frame += 1;
        }
    }
    Ok(Ovis25VisionEncoderInputs {
        position_yx,
        frame_ids,
        window_ids,
    })
}

/// Import a parent or standalone full-attention Ovis2.5 encoder from positioned patches.
/// Returns both post-normalized features and the final pre-norm tokenizer rows.
pub fn import_ovis25_vision_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25VisionEncoder> {
    ensure!(
        options.context_limit.is_none(),
        "Ovis2.5 vision encoder does not use a text context_limit; omit it"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    if is_standalone_vision(&bytes)? {
        return import_standalone_encoder(
            directory,
            &StandaloneVision::parse(&bytes)?,
            admission,
            options,
        );
    }
    let cfg = Parent::parse(&bytes)?;
    let depth = checked_depth(&cfg, options)?;
    let names = (0..depth).flat_map(block::block_keys).collect::<Vec<_>>();
    let keys = POST_KEYS
        .into_iter()
        .chain(names.iter().map(String::as_str))
        .collect::<Vec<_>>();
    let source = open_component_weights(
        directory,
        "visual_tokenizer.vit.vision_model.encoder.",
        &keys,
        admission.clone(),
    )?;
    let (model, layout, dtype) = bind_encoder(&cfg, &source, depth)?;
    let graph = model
        .build(options.graph_limits)
        .context("build the Ovis2.5 packed vision encoder")?;
    let (graph, weights) = bind_graph("ovis25_vision_encoder", graph, &source, admission)?;
    Ok(ImportedOvis25VisionEncoder {
        graph,
        weights,
        dtype,
        layout,
        window_blocks: None,
    })
}

fn import_standalone_encoder(
    directory: &Path,
    cfg: &StandaloneVision,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedOvis25VisionEncoder> {
    let namespaces = standalone_namespaces(cfg, options)?;
    let names = standalone_keys(&namespaces, "post_layernorm.");
    let keys = names.iter().map(String::as_str).collect::<Vec<_>>();
    let source = open_component_weights(directory, "layers.", &keys, admission.clone())?;
    let (model, layout, dtype) = bind_standalone_encoder(
        cfg,
        &source,
        &namespaces,
        "layers.",
        "post_layernorm.",
        cfg.dtype()?,
    )?;
    let graph = model
        .build(options.graph_limits)
        .context("build the standalone Ovis2.5 packed vision encoder")?;
    let (graph, weights) = bind_graph(
        "ovis25_standalone_vision_encoder",
        graph,
        &source,
        admission,
    )?;
    Ok(ImportedOvis25VisionEncoder {
        graph,
        weights,
        dtype,
        layout,
        window_blocks: standalone_window_blocks(cfg)?,
    })
}

pub(super) fn standalone_namespaces(
    cfg: &StandaloneVision,
    options: ImportOptions,
) -> Result<Vec<String>> {
    let depth = cfg.num_hidden_layers.map_or(27, NonZeroUsize::get);
    ensure!(
        depth <= 512 && depth <= options.graph_limits.max_nodes,
        "standalone Ovis2.5 vision depth {depth} exceeds the import limit"
    );
    ensure!(
        cfg.layer_types
            .as_ref()
            .is_none_or(|layers| layers.len() == depth
                && layers
                    .iter()
                    .all(|layer| matches!(layer.as_str(), "full_attention" | "window_attention")))
            && cfg
                .hidden_act
                .as_deref()
                .is_none_or(|activation| activation == "gelu_pytorch_tanh")
            && cfg.output_attentions != Some(true)
            && cfg.output_hidden_states != Some(true),
        "standalone Ovis2.5 vision encoder requires one full_attention or window_attention entry per layer, gelu_pytorch_tanh, and no optional output traces"
    );
    standalone_window_blocks(cfg)?;
    Ok((0..depth).map(|i| format!("layers.{i}.")).collect())
}

pub(super) fn standalone_window_blocks(cfg: &StandaloneVision) -> Result<Option<NonZeroUsize>> {
    if !cfg
        .layer_types
        .iter()
        .flatten()
        .any(|layer| layer == "window_attention")
    {
        return Ok(None);
    }
    let window = cfg.window_size.map_or(112, NonZeroUsize::get);
    let patch = cfg.patch_size.map_or(16, NonZeroUsize::get);
    NonZeroUsize::new(window / cfg.merge() / patch)
        .map(Some)
        .context("standalone Ovis2.5 window_size must cover at least one spatial merge block")
}

pub(super) fn standalone_keys(namespaces: &[String], norm_namespace: &str) -> Vec<String> {
    ["weight", "bias"]
        .into_iter()
        .map(|role| format!("{norm_namespace}{role}"))
        .chain(namespaces.iter().flat_map(|ns| block::keys(ns)))
        .collect()
}

pub(super) fn bind_standalone_encoder(
    cfg: &StandaloneVision,
    source: &AdmittedSafeTensors,
    namespaces: &[String],
    layer_prefix: &str,
    norm_namespace: &str,
    declared: Option<DataType>,
) -> Result<(AffineFrameEncoder, GridRotaryLayout, DataType)> {
    let theta = cfg
        .rope_parameters
        .as_ref()
        .map_or(10_000., |rope| rope.rope_theta);
    ensure!(
        theta.is_finite()
            && theta > 0.
            && cfg
                .rope_parameters
                .as_ref()
                .is_none_or(|rope| rope.rope_type == "axial"),
        "standalone Ovis2.5 vision encoder requires axial RoPE with finite positive rope_theta"
    );
    let geometry = block::BlockGeometry {
        width: cfg.width(),
        heads: cfg.num_attention_heads.map_or(16, NonZeroUsize::get),
        mlp: cfg.intermediate_size.map_or(4304, NonZeroUsize::get),
        eps: cfg.layer_norm_eps.unwrap_or(1e-6),
    };
    let depth = namespaces.len();
    ensure!(
        source
            .tensors()
            .filter(|(key, _)| key.starts_with(layer_prefix))
            .count()
            == depth * block::ROLE_COUNT,
        "standalone Ovis2.5 layer tensors do not match depth {depth}; restore the original tensor roles"
    );
    let mut roles = Roles::in_namespace(source, norm_namespace, "weight", declared)?;
    let dtype = roles.dtype;
    let post_norm = LayerNorm::new(
        roles.take_parameter("weight", &[geometry.width])?,
        Some(roles.take_parameter("bias", &[geometry.width])?),
        geometry.eps,
        DataType::Float32,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected standalone Ovis2.5 post-normalization tensor; restore the original affine parameters"
    );
    let blocks = namespaces
        .iter()
        .map(|ns| geometry.bind(source, ns, Some(dtype), PackedAttentionPrecision::Source))
        .collect::<Result<_>>()?;
    let model = AffineFrameEncoder {
        blocks,
        post_norm,
        theta,
        round_rotary_factors: true,
        windowed: cfg.layer_types.as_ref().map_or_else(Vec::new, |layers| {
            layers
                .iter()
                .map(|layer| layer == "window_attention")
                .collect()
        }),
    };
    Ok((
        model,
        GridRotaryLayout {
            patch_width: geometry.width,
            hidden_width: geometry.width,
            output_width: geometry.width,
            heads: geometry.heads,
            spatial_merge: cfg.merge(),
        },
        dtype,
    ))
}

pub(super) fn checked_depth(cfg: &Parent, options: ImportOptions) -> Result<usize> {
    let v = &cfg.vit_config;
    let depth = block::depth(v)?;
    ensure!(
        depth <= options.graph_limits.max_nodes,
        "Ovis2.5 vision depth {depth} exceeds the graph node budget; raise the budget or restore the original architecture"
    );
    ensure!(
        v.fullatt_block_indexes.is_none(),
        "Ovis2.5 encoder import requires the released all-full-attention profile (vit_config.fullatt_block_indexes=null); windowed layers are unsupported"
    );
    Ok(depth)
}

pub(super) fn bind_encoder(
    cfg: &Parent,
    source: &nxrt_loader::AdmittedSafeTensors,
    depth: usize,
) -> Result<(AffineFrameEncoder, GridRotaryLayout, DataType)> {
    let v = &cfg.vit_config;
    let hidden = v.hidden_size.get();
    let heads = v
        .num_attention_heads
        .context("missing Ovis2.5 vit_config.num_attention_heads; restore original axial geometry")?
        .get();
    let merge = v
        .hidden_stride
        .context("missing Ovis2.5 vit_config.hidden_stride; restore original patch packing")?
        .get();
    let eps = v.layer_norm_eps.context(
        "missing Ovis2.5 vit_config.layer_norm_eps; restore original post-normalization geometry",
    )?;
    let expected = depth
        .checked_mul(block::ROLE_COUNT)
        .context("Ovis2.5 encoder role count exceeds supported geometry")?;
    ensure!(
        source
            .tensors()
            .filter(|(k, _)| k.starts_with("visual_tokenizer.vit.vision_model.encoder."))
            .count()
            == expected,
        "original Ovis2.5 encoder layer tensors do not match configured depth {depth}; restore the checkpoint index and tensor roles"
    );
    let mut roles = Roles::in_namespace(source, POST_NORM, "weight", cfg.dtype()?)?;
    let dtype = roles.dtype;
    let post_norm = LayerNorm::new(
        roles.take_parameter("weight", &[hidden])?,
        Some(roles.take_parameter("bias", &[hidden])?),
        eps,
        DataType::Float32,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Ovis2.5 post-normalization tensor; restore the original weight and bias"
    );
    let blocks = (0..depth)
        .map(|i| block::bind_block(cfg, source, i))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        blocks.iter().all(|block| block.dtype == dtype),
        "Ovis2.5 post-normalization and encoder blocks disagree on checkpoint precision; restore the original homogeneous tensors"
    );
    // Full attention is permutation-equivariant within each frame, so the
    // source's reversible window ordering can be omitted for this profile.
    let model = AffineFrameEncoder {
        blocks,
        post_norm,
        theta: 10_000.,
        round_rotary_factors: false,
        windowed: Vec::new(),
    };
    let layout = GridRotaryLayout {
        patch_width: hidden,
        hidden_width: hidden,
        output_width: hidden,
        heads,
        spatial_merge: merge,
    };
    Ok((model, layout, dtype))
}
