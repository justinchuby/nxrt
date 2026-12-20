//! Mtp proposal graph recognition and port binding.
use super::{CachePair, cache_axis, is_present_output, kv_suffix, matches_name};
use crate::{MobiusError, Result};
use nxrt_ir::{DataType, graph_io::GraphIo};

/// Introspected MTP-head graph signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpHeadSignature {
    /// Model hidden size `H` (last dim of `inputs_embeds` / `mtp_hidden`).
    pub hidden_size: usize,
    /// Number of key/value heads `KVH` in the head's own cache.
    pub kv_heads: usize,
    /// Per-head dimension `D` of the head's own cache.
    pub head_dim: usize,
    /// Number of KV layers in the head (single-layer for Qwen3.6 MTP).
    pub layers: usize,
    /// KV tensor element type.
    pub dtype: DataType,
    /// Element type shared by `inputs_embeds`, `hidden_states`, and MTP state.
    pub activation_dtype: DataType,
}

pub struct MtpIo {
    pub embeds_input: String,
    pub hidden_input: String,
    pub mask_input: Option<String>,
    pub position_input: Option<String>,
    pub hidden_output: String,
    pub state_output: Option<String>,
    pub hidden_rank: usize,
}

/// Resolve a matching head and reject inconsistent port metadata.
pub fn detect_mtp_head<T: GraphIo + ?Sized>(
    session: &T,
    embedding_input_name: &str,
    hidden_input_name: &str,
    hidden_output_name: &str,
    state_output_name: Option<&str>,
    state_bindings: &[(String, String)],
) -> Result<Option<(MtpHeadSignature, Vec<CachePair>, MtpIo)>> {
    let embeds_input = session
        .inputs()
        .iter()
        .find(|input| input.name == embedding_input_name);
    let hidden_input = session
        .inputs()
        .iter()
        .find(|input| input.name == hidden_input_name);
    let hidden_output = session
        .outputs()
        .iter()
        .find(|output| output.name == hidden_output_name);
    let (Some(embeds_input), Some(hidden_input), Some(hidden_output)) =
        (embeds_input, hidden_input, hidden_output)
    else {
        return Ok(None);
    };

    let hidden_size = last_positive_dim(&embeds_input.shape).ok_or_else(|| {
        MobiusError::InvalidArgument("inputs_embeds must have a static hidden dimension".into())
    })?;
    if !matches!(
        embeds_input.dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || hidden_input.dtype != embeds_input.dtype
        || hidden_output.dtype != embeds_input.dtype
    {
        return Err(MobiusError::InvalidArgument(format!(
            "MTP activation inputs/output must share Float32, Float16, or BFloat16 dtype; got embeds={:?}, hidden={:?}, output={:?}",
            embeds_input.dtype, hidden_input.dtype, hidden_output.dtype
        )));
    }
    let state_output = state_output_name
        .map(|name| {
            session
                .outputs()
                .iter()
                .find(|output| output.name == name)
                .ok_or_else(|| {
                    MobiusError::InvalidArgument(format!(
                        "MTP recurrent state output '{name}' was not found"
                    ))
                })
        })
        .transpose()?;
    if let Some(state_output) = state_output
        && state_output.dtype != embeds_input.dtype
    {
        return Err(MobiusError::InvalidArgument(format!(
            "MTP recurrent state output '{}' dtype {:?} does not match activation dtype {:?}",
            state_output.name, state_output.dtype, embeds_input.dtype
        )));
    }

    let kv_pairs = infer_mtp_kv_pairs(session, state_bindings)?;
    let (kv_heads, head_dim, dtype) = if let Some(pair) = kv_pairs.first() {
        let shape = &pair.input.shape;
        let kv_heads = usize::try_from(shape[1].max(1)).unwrap_or(1);
        let head_dim = usize::try_from(shape[shape.len() - 1].max(1)).unwrap_or(1);
        (kv_heads, head_dim, pair.input.dtype)
    } else {
        (0, 0, DataType::Float32)
    };

    let mask_input = session
        .inputs()
        .iter()
        .find(|input| matches_name(&input.name, "attention_mask"))
        .map(|input| input.name.clone());
    let position_input = session
        .inputs()
        .iter()
        .find(|input| matches_name(&input.name, "position_ids"))
        .map(|input| input.name.clone());

    let signature = MtpHeadSignature {
        hidden_size,
        kv_heads,
        head_dim,
        layers: kv_pairs
            .iter()
            .filter(|pair| {
                kv_suffix(&pair.present)
                    .map(|suffix| suffix.ends_with("key"))
                    .unwrap_or(false)
            })
            .count(),
        dtype,
        activation_dtype: embeds_input.dtype,
    };
    let io = MtpIo {
        embeds_input: embeds_input.name.clone(),
        hidden_input: hidden_input.name.clone(),
        mask_input,
        position_input,
        hidden_output: hidden_output.name.clone(),
        state_output: state_output.map(|output| output.name.clone()),
        hidden_rank: hidden_input.shape.len(),
    };
    Ok(Some((signature, kv_pairs, io)))
}

fn infer_mtp_kv_pairs<T: GraphIo + ?Sized>(
    session: &T,
    state_bindings: &[(String, String)],
) -> Result<Vec<CachePair>> {
    let mut pairs = Vec::new();
    for output in session.outputs() {
        if state_bindings
            .iter()
            .any(|(_, bound)| bound == &output.name)
        {
            continue;
        }
        if !is_present_output(&output.name) {
            continue;
        }
        let Some(suffix) = kv_suffix(&output.name) else {
            continue;
        };
        let Some(input) = session
            .inputs()
            .iter()
            .find(|input| kv_suffix(&input.name).as_deref() == Some(suffix.as_str()))
        else {
            continue;
        };
        // The explicit owner claims the input as well as its selected output;
        // another legacy-looking debug output must not create a second cache.
        if state_bindings.iter().any(|(bound, _)| bound == &input.name) {
            continue;
        }
        if input.dtype != DataType::Float32
            && input.dtype != DataType::Float16
            && input.dtype != DataType::BFloat16
        {
            return Err(MobiusError::InvalidArgument(format!(
                "MTP KV input '{}' must be Float32, Float16, or BFloat16, got {:?}",
                input.name, input.dtype
            )));
        }
        if input.shape.len() < 2 {
            return Err(MobiusError::InvalidArgument(format!(
                "MTP KV input '{}' has unsupported shape {:?}",
                input.name, input.shape
            )));
        }
        let seq_axis = cache_axis("MTP", input, output)?;
        pairs.push(CachePair {
            past: input.name.clone(),
            present: output.name.clone(),
            input: input.clone(),
            seq_axis,
        });
    }
    Ok(pairs)
}

fn last_positive_dim(shape: &[i64]) -> Option<usize> {
    shape.last().and_then(|&dim| usize::try_from(dim).ok())
}

/// Resolve the generated head's recurrence from its declared state lifetime.
pub fn cache_mode(state: &nxrt_metadata::ProposalState) -> nxrt_metadata::ProposalCacheMode {
    use nxrt_metadata::{ProposalCacheMode, ProposalState};
    match state {
        ProposalState::ProposalLocal => ProposalCacheMode::HiddenThreaded,
        ProposalState::AcceptedPrefix { .. } => ProposalCacheMode::GrowCache,
    }
}

/// Graph bindings and cache policy for the Mtp head.
#[derive(Debug, Clone)]
pub struct MtpDecodeOptions {
    /// Draft-cache strategy. Defaults to [`nxrt_metadata::ProposalCacheMode::HiddenThreaded`],
    /// which is safe for both the tiny fixture and any head that only needs the
    /// hidden state threaded forward.
    pub kv_mode: nxrt_metadata::ProposalCacheMode,
    /// Batch size for the head forward. Speculation uses 1.
    pub batch_size: i64,
    /// Number of Hyper-Connection lanes in `hidden_states`.
    pub hc_mult: usize,
    /// Bind `hidden_states` as rank 4 `[B,S,C,H]` instead of legacy rank 3.
    pub hidden_state_rank4: bool,
    /// Exact graph input receiving the previous token embedding.
    pub embedding_input: String,
    /// Exact graph input receiving target or recurrent hidden features.
    pub hidden_input: String,
    /// Exact sidecar output consumed by the target LM head.
    pub hidden_output: String,
    /// Exact recurrent HC-state output. Legacy `hc_mult == 1` heads may omit it.
    pub state_output: Option<String>,
}

impl Default for MtpDecodeOptions {
    fn default() -> Self {
        Self {
            kv_mode: nxrt_metadata::ProposalCacheMode::HiddenThreaded,
            batch_size: 1,
            hc_mult: 1,
            hidden_state_rank4: false,
            embedding_input: "inputs_embeds".into(),
            hidden_input: "hidden_states".into(),
            hidden_output: "mtp_hidden".into(),
            state_output: None,
        }
    }
}

impl MtpHeadSignature {
    /// Detect the default export using the same port defaults as binding.
    pub fn detect(graph: &impl GraphIo) -> Result<Option<MtpHeadSignature>> {
        let opts = MtpDecodeOptions::default();
        Ok(detect_mtp_head(
            graph,
            &opts.embedding_input,
            &opts.hidden_input,
            &opts.hidden_output,
            opts.state_output.as_deref(),
            &[],
        )?
        .map(|(signature, _, _)| signature))
    }
}

/// The resolved decode ABI with an MTP sidecar's target hidden output filled in.
///
/// `None` unless the package resolves an ABI that names no hidden output *and*
/// the model directory declares an MTP sidecar that names one, so every other
/// model keeps exactly the ABI it resolved.
pub fn target_decoder_abi(
    metadata: &nxrt_metadata::InferenceMetadata,
) -> Option<nxrt_metadata::DecoderAbi> {
    let io = metadata.decoder_io()?;
    let speculative = metadata.speculative.as_ref()?;
    let nxrt_metadata::SpeculativeProposalExecution::RecurrentHead { target_hidden, .. } =
        &speculative.proposal_execution
    else {
        return None;
    };
    decoder_io_seeded_with(io, &target_hidden.output)
}

/// Name `target_hidden_output` as the ABI's hidden output, or decline.
///
/// Declines when the ABI already names one -- a declared port is authoritative
/// and a sidecar must not redirect the target's own contract -- and when the
/// sidecar names nothing, which would otherwise install an empty port name that
/// reads as "declared" everywhere downstream.
fn decoder_io_seeded_with(
    io: &nxrt_metadata::DecoderAbi,
    target_hidden_output: &str,
) -> Option<nxrt_metadata::DecoderAbi> {
    if !io.hidden_output.as_deref().unwrap_or_default().is_empty() {
        return None;
    }
    if target_hidden_output.is_empty() {
        return None;
    }
    let mut seeded = io.clone();
    seeded.hidden_output = Some(target_hidden_output.to_string());
    Some(seeded)
}

#[cfg(test)]
mod mtp_seed_tests {
    use super::*;

    fn io_with_hidden_output(hidden_output: Option<&str>) -> nxrt_metadata::DecoderAbi {
        let mut value = serde_json::json!({});
        if let Some(name) = hidden_output {
            value["hidden_output"] = serde_json::json!(name);
        }
        serde_json::from_value(value).expect("model io spec parses")
    }

    /// The seed the sidecar names has to reach the ABI, or the native session
    /// never records the hidden state the draft head is supposed to consume.
    #[test]
    fn a_sidecar_seed_names_the_hidden_output_an_abi_left_unset() {
        let io = io_with_hidden_output(None);

        let seeded = decoder_io_seeded_with(&io, "hidden_states").expect("seed applies");

        assert_eq!(seeded.hidden_output.as_deref(), Some("hidden_states"));
    }

    /// A declared port is authoritative: a sidecar must not redirect the
    /// target's own contract at load time.
    #[test]
    fn a_declared_hidden_output_outranks_the_sidecar_seed() {
        let io = io_with_hidden_output(Some("last_hidden_state"));

        assert!(decoder_io_seeded_with(&io, "hidden_states").is_none());
    }

    /// An empty seed must decline rather than install `""`, which would read as
    /// a declared port everywhere downstream.
    #[test]
    fn an_unnamed_seed_declines_instead_of_declaring_an_empty_port() {
        let io = io_with_hidden_output(None);

        assert!(decoder_io_seeded_with(&io, "").is_none());
    }
}
