use super::*;
use nxrt_mobius::models::frame_boundary::{BoundaryBlock, FrameBoundary};

#[derive(Deserialize)]
struct AlignmentConfig {
    alignment_head_config: Alignment,
}

#[derive(Deserialize)]
struct Alignment {
    model_type: String,
    word_boundary_layer: usize,
    hidden_size: NonZeroUsize,
    kernel_size: NonZeroUsize,
    word_boundary_dilations: Vec<NonZeroUsize>,
    hidden_act: Option<String>,
}

pub struct ImportedCohereAsrV2Boundary {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    /// Zero-based encoder block ordinal; use its output before final RMS.
    pub encoder_layer: usize,
}

/// Import the original word-boundary head without alignment postprocessing.
pub fn import_cohere_asr_v2_boundary_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedCohereAsrV2Boundary> {
    ensure!(
        options.context_limit.is_none(),
        "Cohere ASR v2 boundary prediction does not take a context_limit"
    );
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = Config::parse(&bytes)?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let (layer, head) = bind_boundary(&bytes, &cfg, &source, options.graph_limits.max_nodes)?;
    let graph = head
        .build(cfg.encoder_config.num_mel_bins, options.graph_limits)
        .context("build Cohere ASR v2 word-boundary logits")?;
    let (artifact, weights) = bind_component(
        "cohere_asr_v2_boundary",
        ComponentArtifact::from_graph(graph),
        &source,
        admission,
    )?;
    Ok(ImportedCohereAsrV2Boundary {
        graph: artifact.into_parts().0,
        weights,
        encoder_layer: layer,
    })
}

pub(super) fn bind_boundary(
    bytes: &[u8],
    cfg: &Config,
    source: &AdmittedSafeTensors,
    max_nodes: usize,
) -> Result<(usize, FrameBoundary)> {
    let alignment = serde_json::from_slice::<AlignmentConfig>(bytes)
        .context("read original Cohere ASR v2 boundary configuration")?
        .alignment_head_config;
    let enc = &cfg.encoder_config;
    let depth = enc
        .num_hidden_layers
        .context("Cohere ASR v2 boundary head requires encoder_config.num_hidden_layers")?
        .get();
    let layer = alignment.word_boundary_layer;
    let kernel = alignment.kernel_size.get();
    ensure!(
        alignment.model_type == "cohere_asr_v2_alignment_head"
            && layer < depth
            && kernel % 2 == 1
            && !alignment.word_boundary_dilations.is_empty()
            && alignment.word_boundary_dilations.len() <= max_nodes,
        "Cohere ASR v2 boundary head needs the original alignment configuration, layer {layer} within depth {depth}, an odd kernel, and nonempty dilations within the graph budget"
    );
    let activation = match alignment.hidden_act.as_deref().unwrap_or("gelu") {
        "gelu" => Activation::GeluErf,
        other => anyhow::bail!(
            "unsupported Cohere ASR v2 boundary activation {other:?}; use the original GELU config"
        ),
    };
    let mut roles = Roles::in_namespace(
        source,
        "aux_ctc.boundary_head.",
        "enc_proj.weight",
        cfg.dtype()?,
    )?;
    let width = alignment.hidden_size.get();
    let projection = Linear::new(
        roles.take_parameter("enc_proj.weight", &[width, enc.hidden_size.get()])?,
        Some(roles.take_parameter("enc_proj.bias", &[width])?),
        DataType::Float32,
    )?;
    let subframes = roles.take_parameter("sub", &[enc.subsampling_factor.get(), width])?;
    let conv = |roles: &mut Roles<'_>, p: &str, shape: [usize; 3]| -> Result<_> {
        Ok(AffineConv1d {
            weight: roles.take_parameter(&format!("{p}.weight"), &shape)?,
            bias: Some(roles.take_parameter(&format!("{p}.bias"), &[shape[0]])?),
        })
    };
    let mel_projection = conv(&mut roles, "mel_proj", [width, enc.num_mel_bins.get(), 5])?;
    let blocks = alignment
        .word_boundary_dilations
        .into_iter()
        .enumerate()
        .map(|(i, dilation)| {
            let p = format!("blocks.{i}");
            Ok(BoundaryBlock {
                scale: roles.take_parameter(&format!("{p}.norm.weight"), &[width])?,
                bias: roles.take_parameter(&format!("{p}.norm.bias"), &[width])?,
                temporal: conv(&mut roles, &format!("{p}.conv"), [width, width, kernel])?,
                pointwise: conv(&mut roles, &format!("{p}.pw"), [width, width, 1])?,
                dilation,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let classifier = conv(&mut roles, "out", [2, width, 1])?;
    ensure!(
        roles.source.is_empty(),
        "unexpected Cohere ASR v2 boundary tensor {:?}; restore the original boundary head",
        roles.source.keys().next()
    );
    Ok((
        layer,
        FrameBoundary {
            encoder_projection: projection,
            subframes,
            mel_projection,
            blocks,
            activation,
            classifier,
            input_dtype: roles.dtype,
        },
    ))
}
