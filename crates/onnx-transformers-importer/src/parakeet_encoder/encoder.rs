use super::{
    attention::{AttentionFields, bind_attention},
    *,
};
use nxrt_mobius::{
    models::{
        conformer_convolution::{AffineConv1d, ConformerConvolution},
        relative_conformer::{
            RelativeConformerBlock, build_relative_conformer, build_relative_conformer_ctc,
        },
    },
    nn::{LayerNorm, Linear, Mlp},
};

#[derive(Deserialize)]
struct NestedStack {
    encoder_config: EncoderStack,
}

#[derive(Deserialize)]
struct EncoderStack {
    #[serde(flatten)]
    attention: AttentionFields,
    #[serde(flatten)]
    stack: Stack,
}

#[derive(Deserialize)]
struct Stack {
    intermediate_size: NonZeroUsize,
    hidden_act: Option<String>,
    conv_kernel_size: NonZeroUsize,
    convolution_bias: Option<bool>,
    scale_input: Option<bool>,
}

#[derive(Deserialize)]
struct Ctc {
    vocab_size: NonZeroUsize,
    pad_token_id: usize,
}

pub struct ImportedParakeetCtc {
    pub graph: Graph,
    pub weights: Arc<WeightStore>,
    pub blank_token_id: usize,
}

/// Import original Parakeet CTC mel features to logits and their Int32 mask.
pub fn import_parakeet_ctc_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedParakeetCtc> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "parakeet_ctc",
        "Parakeet CTC requires the original parakeet_ctc parent; supply the checkpoint with the convolutional CTC head"
    );
    let ctc: Ctc =
        serde_json::from_slice(&bytes).context("read Parakeet CTC vocab_size and pad_token_id")?;
    ensure!(
        ctc.pad_token_id < ctc.vocab_size.get(),
        "Parakeet CTC blank ID {} is outside vocabulary {}; restore the original pad_token_id",
        ctc.pad_token_id,
        ctc.vocab_size
    );
    let blank_token_id = ctc.pad_token_id;
    let (graph, weights) = import_encoder(directory, admission, options, &bytes, Some(ctc))?;
    Ok(ImportedParakeetCtc {
        graph,
        weights,
        blank_token_id,
    })
}

/// Import a standalone Parakeet encoder or the encoder of the original TDT parent.
/// Inputs are Float32 processor-padded features and a Boolean right-padding mask.
pub fn import_parakeet_encoder_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<(Graph, Arc<WeightStore>)> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    import_encoder(directory, admission, options, &bytes, None)
}

fn import_encoder(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    bytes: &[u8],
    ctc: Option<Ctc>,
) -> Result<(Graph, Arc<WeightStore>)> {
    ensure!(
        options.context_limit.is_none(),
        "Parakeet encoder does not use a text context_limit"
    );
    let (config, EncoderStack { attention, stack }, namespace) =
        match resolver::checkpoint_identity(bytes)?.model_type.as_str() {
            model_type @ ("parakeet_tdt" | "parakeet_rnnt" | "parakeet_ctc") => (
                if model_type == "parakeet_ctc" {
                    let parent = Parent::parse_layout(bytes, "ParakeetForCTC")?;
                    let dtype = parent.encoder_dtype()?;
                    ensure!(
                        matches!(dtype, Some(DataType::Float32 | DataType::BFloat16)),
                        "Parakeet CTC needs a Float32 or BF16 inference declaration and original Float32 tensor storage; got config dtype {dtype:?}"
                    );
                    parent
                } else if model_type == "parakeet_rnnt" {
                    let parent = Parent::parse_layout(bytes, "ParakeetForRNNT")?;
                    require_float32(parent.encoder_dtype()?)?;
                    parent
                } else {
                    Parent::parse(bytes)?
                }
                .encoder_config,
                serde_json::from_slice::<NestedStack>(bytes)
                    .context("read original Parakeet Conformer geometry")?
                    .encoder_config,
                "encoder.",
            ),
            "parakeet_encoder" => {
                let config: Encoder = serde_json::from_slice(bytes)
                    .context("read standalone Parakeet encoder config")?;
                ensure!(
                    config
                        .architectures
                        .as_deref()
                        .is_none_or(|a| a == ["ParakeetEncoder"]),
                    "standalone Parakeet encoder must declare ParakeetEncoder; restore the original config"
                );
                require_float32(config.declared_dtype(None)?)?;
                let fields = serde_json::from_slice(bytes)
                    .context("read standalone Parakeet Conformer geometry")?;
                (config, fields, "")
            }
            other => anyhow::bail!(
                "Parakeet encoder cannot read model_type {other:?}; supply a parakeet_encoder, parakeet_tdt, parakeet_rnnt or parakeet_ctc checkpoint"
            ),
        };
    let depth = attention.num_hidden_layers.get();
    let hidden = config.hidden_size.get();
    let inner = stack.intermediate_size.get();
    let kernel = stack.conv_kernel_size.get();
    ensure!(
        depth <= options.graph_limits.max_nodes && kernel % 2 == 1,
        "Parakeet TDT encoder requires depth {depth} within the graph budget and an odd convolution kernel; check the original config"
    );
    let act = match stack.hidden_act.as_deref().unwrap_or("silu") {
        "silu" => Activation::Silu,
        other => anyhow::bail!(
            "unsupported Parakeet TDT encoder activation {other:?}; use the original SiLU configuration"
        ),
    };
    let double = hidden
        .checked_mul(2)
        .context("Parakeet convolution GLU width overflowed")?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    // The CTC release's BF16 inference declaration does not change its Float32 storage.
    let stem = bind_stem(&config, &source, namespace)?;
    let dtype = DataType::Float32;
    let mut blocks = Vec::with_capacity(depth);
    for i in 0..depth {
        let prefix = format!("{namespace}layers.{i}.");
        let mut roles =
            Roles::in_namespace(&source, &prefix, "norm_feed_forward1.weight", Some(dtype))?;
        let norm = |r: &mut Roles<'_>, p: &str| -> Result<_> {
            Ok(LayerNorm::new(
                r.take_parameter(&format!("{p}.weight"), &[hidden])?,
                Some(r.take_parameter(&format!("{p}.bias"), &[hidden])?),
                1e-5,
                dtype,
            )?)
        };
        let ffn = |r: &mut Roles<'_>, n| -> Result<_> {
            let mut linear = |i, out, input| -> Result<_> {
                let key = format!("feed_forward{n}.linear{i}");
                let w = r.take_parameter(&format!("{key}.weight"), &[out, input])?;
                let b = attention
                    .attention_bias
                    .then(|| r.take_parameter(&format!("{key}.bias"), &[out]))
                    .transpose()?;
                Ok(Linear::new(w, b, dtype)?)
            };
            let mlp = Mlp::new(linear(1, inner, hidden)?, linear(2, hidden, inner)?, act)?;
            Ok((norm(r, &format!("norm_feed_forward{n}"))?, mlp))
        };
        let mut conv = |key: &str, shape: [usize; 3]| -> Result<_> {
            let weight = roles.take_parameter(&format!("conv.{key}.weight"), &shape)?;
            let bias = stack
                .convolution_bias
                .unwrap_or(true)
                .then(|| roles.take_parameter(&format!("conv.{key}.bias"), &[shape[0]]))
                .transpose()?;
            Ok(AffineConv1d { weight, bias })
        };
        let expand = conv("pointwise_conv1", [double, hidden, 1])?;
        let depthwise = conv("depthwise_conv", [hidden, 1, kernel])?;
        let project = conv("pointwise_conv2", [hidden, hidden, 1])?;
        let mut bn = |key: &str| roles.take_parameter(&format!("conv.norm.{key}"), &[hidden]);
        let normalization = [
            bn("weight")?,
            bn("bias")?,
            bn("running_mean")?,
            bn("running_var")?,
        ];
        if let Some(counter) = roles.source.remove("conv.norm.num_batches_tracked") {
            ensure!(
                counter.dtype == DataType::Int64 && counter.shape.is_empty(),
                "Parakeet {prefix}conv.norm.num_batches_tracked must be an original Int64 scalar"
            );
        }
        blocks.push(RelativeConformerBlock {
            first_ffn: ffn(&mut roles, 1)?,
            attention: (
                norm(&mut roles, "norm_self_att")?,
                bind_attention(&attention, hidden, &source, namespace, i)?,
            ),
            convolution: (
                norm(&mut roles, "norm_conv")?,
                ConformerConvolution {
                    expand,
                    depthwise,
                    project,
                    normalization,
                    activation: act,
                    dtype,
                },
            ),
            last_ffn: ffn(&mut roles, 2)?,
            output_norm: norm(&mut roles, "norm_out")?,
        });
        ensure!(
            roles.source.keys().all(|k| k.starts_with("self_attn.")),
            "unexpected Parakeet encoder tensor under {prefix}: {:?}; restore the original block",
            roles.source.keys().find(|k| !k.starts_with("self_attn."))
        );
    }
    let input_scale = if stack.scale_input.unwrap_or(true) {
        (hidden as f64).sqrt() as f32
    } else {
        1.
    };
    let (name, graph) = if let Some(ctc) = ctc {
        let vocab = ctc.vocab_size.get();
        let mut roles = Roles::in_namespace(&source, "ctc_head.", "weight", Some(dtype))?;
        let head = AffineConv1d {
            weight: roles.take_parameter("weight", &[vocab, hidden, 1])?,
            bias: Some(roles.take_parameter("bias", &[vocab])?),
        };
        ensure!(
            roles.source.is_empty(),
            "unexpected Parakeet CTC head tensor {:?}; restore the original pointwise convolution",
            roles.source.keys().next()
        );
        (
            "parakeet_ctc",
            build_relative_conformer_ctc(&stem, &blocks, input_scale, &head, options.graph_limits),
        )
    } else {
        (
            "parakeet_encoder",
            build_relative_conformer(&stem, &blocks, input_scale, options.graph_limits),
        )
    };
    bind_output(
        name,
        graph.context("compose the Parakeet mel subsampler and relative Conformer")?,
        &source,
        admission,
    )
}
