use super::*;
use nxrt_mobius::{
    models::transducer_step::{TransducerLstm, TransducerStep},
    nn::Linear,
};

#[derive(Deserialize)]
struct Decoder {
    vocab_size: NonZeroUsize,
    blank_token_id: i64,
    decoder_hidden_size: NonZeroUsize,
    num_decoder_layers: NonZeroUsize,
    hidden_act: Option<String>,
}

#[derive(Deserialize)]
struct Tdt {
    durations: Vec<usize>,
}

#[derive(Deserialize)]
struct Rnnt {
    #[serde(default = "default_max_symbols_per_step")]
    max_symbols_per_step: NonZeroUsize,
}

fn default_max_symbols_per_step() -> NonZeroUsize {
    NonZeroUsize::new(10).unwrap()
}

pub struct ImportedParakeetTdtStep {
    pub component: ComponentArtifact,
    pub weights: Arc<WeightStore>,
    pub vocab_size: NonZeroUsize,
    pub blank_token_id: i64,
    /// Duration values in the order of their logit lanes after the vocabulary.
    pub durations: Vec<usize>,
}

pub struct ImportedParakeetRnntStep {
    pub component: ComponentArtifact,
    pub weights: Arc<WeightStore>,
    pub vocab_size: NonZeroUsize,
    pub blank_token_id: i64,
    pub max_symbols_per_step: NonZeroUsize,
}

/// Import one TDT predictor/joint step with atomic LSTM H/C feedback and
/// cached predictor output. Token and frame advancement are caller-owned.
pub fn import_parakeet_tdt_step_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedParakeetTdtStep> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    let cfg = Parent::parse(&bytes)?;
    let Tdt { durations } =
        serde_json::from_slice(&bytes).context("read original Parakeet TDT durations")?;
    ensure!(
        !durations.is_empty(),
        "Parakeet TDT requires nonempty durations; restore the original config"
    );
    let (component, weights, dec) = import_step(
        directory,
        admission,
        options,
        &bytes,
        cfg,
        durations.len(),
        "parakeet_tdt_step",
    )?;
    Ok(ImportedParakeetTdtStep {
        component,
        weights,
        vocab_size: dec.vocab_size,
        blank_token_id: dec.blank_token_id,
        durations,
    })
}

/// Import an RNN-T predictor/joint step with vocabulary-only logits and
/// typed predictor and LSTM feedback. Frame advancement is caller-owned.
pub fn import_parakeet_rnnt_step_checkpoint(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
) -> Result<ImportedParakeetRnntStep> {
    let bytes = read_checkpoint_metadata(directory, CONFIG, 1024 * 1024)?;
    ensure!(
        resolver::checkpoint_identity(&bytes)?.model_type == "parakeet_rnnt",
        "Parakeet RNN-T step requires the original parakeet_rnnt parent"
    );
    let cfg = Parent::parse_layout(&bytes, "ParakeetForRNNT")?;
    require_float32(cfg.encoder_dtype()?)?;
    let Rnnt {
        max_symbols_per_step,
    } = serde_json::from_slice(&bytes)
        .context("read Parakeet RNN-T max_symbols_per_step; use a positive symbol limit")?;
    let (component, weights, dec) = import_step(
        directory,
        admission,
        options,
        &bytes,
        cfg,
        0,
        "parakeet_rnnt_step",
    )?;
    Ok(ImportedParakeetRnntStep {
        component,
        weights,
        vocab_size: dec.vocab_size,
        blank_token_id: dec.blank_token_id,
        max_symbols_per_step,
    })
}

fn import_step(
    directory: &Path,
    admission: Arc<dyn ExternalMappingAdmission>,
    options: ImportOptions,
    bytes: &[u8],
    cfg: Parent,
    duration_lanes: usize,
    name: &str,
) -> Result<(ComponentArtifact, Arc<WeightStore>, Decoder)> {
    ensure!(
        options.context_limit.is_none(),
        "Parakeet transducer predictor does not use a context_limit"
    );
    let dec: Decoder = serde_json::from_slice(bytes)
        .context("read original Parakeet transducer predictor configuration")?;
    let hidden = dec.decoder_hidden_size.get();
    let depth = dec.num_decoder_layers.get();
    let gate = hidden
        .checked_mul(4)
        .context("Parakeet TDT IFGO gate width overflows; restore the original decoder geometry")?;
    ensure!(
        depth <= options.graph_limits.max_nodes
            && dec.hidden_act.as_deref().unwrap_or("relu") == "relu"
            && usize::try_from(dec.blank_token_id).is_ok_and(|id| id < dec.vocab_size.get()),
        "Parakeet transducer step requires the original ReLU head, blank within vocabulary and a decoder depth within the graph budget"
    );
    let lanes = dec
        .vocab_size
        .get()
        .checked_add(duration_lanes)
        .context("Parakeet TDT vocabulary plus duration width overflows")?;
    let source = open_checkpoint_weights(directory, admission.clone())?;
    let mut roles = Roles::in_namespace(
        &source,
        "",
        "decoder.embedding.weight",
        Some(DataType::Float32),
    )?;
    let affine = |r: &mut Roles<'_>, p: &str, out, input| -> Result<_> {
        Ok(Linear::new(
            r.take_parameter(&format!("{p}.weight"), &[out, input])?,
            Some(r.take_parameter(&format!("{p}.bias"), &[out])?),
            DataType::Float32,
        )?)
    };
    let layers = (0..depth)
        .map(|i| -> Result<_> {
            Ok(TransducerLstm {
                input_weight: roles
                    .take_parameter(&format!("decoder.lstm.weight_ih_l{i}"), &[gate, hidden])?,
                recurrent_weight: roles
                    .take_parameter(&format!("decoder.lstm.weight_hh_l{i}"), &[gate, hidden])?,
                input_bias: roles.take_parameter(&format!("decoder.lstm.bias_ih_l{i}"), &[gate])?,
                recurrent_bias: roles
                    .take_parameter(&format!("decoder.lstm.bias_hh_l{i}"), &[gate])?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let decoder = TransducerStep {
        embedding: roles
            .take_parameter("decoder.embedding.weight", &[dec.vocab_size.get(), hidden])?,
        layers,
        encoder_projection: affine(
            &mut roles,
            "encoder_projector",
            hidden,
            cfg.encoder_config.hidden_size.get(),
        )?,
        decoder_projection: affine(&mut roles, "decoder.decoder_projector", hidden, hidden)?,
        joint: affine(&mut roles, "joint.head", lanes, hidden)?,
        activation: Activation::Relu,
        blank_token_id: dec.blank_token_id,
    };
    ensure!(
        !roles.source.keys().any(|p| p.starts_with("decoder.")
            || p.starts_with("joint.")
            || p.starts_with("encoder_projector.")),
        "unexpected Parakeet TDT predictor tensor {:?}; restore the original decoder and joint weights",
        roles.source.keys().find(|p| p.starts_with("decoder.")
            || p.starts_with("joint.")
            || p.starts_with("encoder_projector."))
    );
    let component = decoder
        .build(options.graph_limits)
        .context("build the Parakeet TDT predictor and joint with typed feedback")?;
    let (component, weights) = bind_component(name, component, &source, admission)?;
    Ok((component, weights, dec))
}
