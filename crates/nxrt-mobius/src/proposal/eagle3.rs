//! Eagle3 proposal graph recognition and port binding.
use super::{CachePair, cache_axis, is_present_output, kv_suffix, matches_name};
use crate::{MobiusError, Result};
use nxrt_ir::{DataType, graph_io::GraphIo};

/// Introspected EAGLE-3 draft-head graph signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Eagle3HeadSignature {
    /// Element type shared by embeddings, target context, recurrence, and outputs.
    pub activation_dtype: DataType,
    /// Token embedding and recycled-hidden width.
    pub hidden_size: usize,
    /// Width of the concatenated target hidden-state input.
    pub fused_hidden_size: usize,
    /// Number of logits emitted by the draft head.
    pub draft_vocab_size: usize,
}

pub struct Eagle3Io {
    pub embeds_input: String,
    pub fused_hidden_input: String,
    pub recycled_hidden_input: String,
    pub mask_input: Option<String>,
    pub position_input: Option<String>,
    pub logits_output: String,
    pub hidden_output: String,
}

/// Resolve a matching head and reject inconsistent port metadata.
pub fn detect_eagle3_head(
    session: &(impl GraphIo + ?Sized),
) -> Result<Option<(Eagle3HeadSignature, Vec<CachePair>, Eagle3Io)>> {
    let input = |target: &str| {
        session
            .inputs()
            .iter()
            .find(|input| matches_name(&input.name, target))
    };
    let output = |target: &str| {
        session
            .outputs()
            .iter()
            .find(|output| matches_name(&output.name, target))
    };
    let (Some(embeds), Some(fused), Some(recycled), Some(logits), Some(hidden)) = (
        input("inputs_embeds"),
        input("fused_hidden"),
        input("recycled_hidden"),
        output("draft_logits"),
        output("next_hidden"),
    ) else {
        return Ok(None);
    };
    let activation_dtype = embeds.dtype;
    for info in [embeds, fused, recycled, logits, hidden] {
        if !matches!(
            info.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(MobiusError::InvalidArgument(format!(
                "chained proposer tensor '{}' must be Float32, Float16, or BFloat16, got {:?}",
                info.name, info.dtype
            )));
        }
        if info.dtype != activation_dtype {
            return Err(MobiusError::InvalidArgument(format!(
                "chained proposer activation tensors must share one dtype; '{}' is {:?}, expected {:?}",
                info.name, info.dtype, activation_dtype
            )));
        }
    }
    let hidden_size = last_positive_dim(&embeds.shape).ok_or_else(|| {
        MobiusError::InvalidArgument("inputs_embeds must have a static hidden dimension".into())
    })?;
    if last_positive_dim(&recycled.shape) != Some(hidden_size)
        || last_positive_dim(&hidden.shape) != Some(hidden_size)
    {
        return Err(MobiusError::InvalidArgument(
            "EAGLE-3 inputs_embeds, recycled_hidden, and next_hidden widths must match".into(),
        ));
    }
    let fused_hidden_size = last_positive_dim(&fused.shape).ok_or_else(|| {
        MobiusError::InvalidArgument("fused_hidden must have a static last dimension".into())
    })?;
    let draft_vocab_size = last_positive_dim(&logits.shape).ok_or_else(|| {
        MobiusError::InvalidArgument("draft_logits must have a static vocabulary dimension".into())
    })?;
    let kv_pairs = infer_eagle3_kv_pairs(session)?;
    let signature = Eagle3HeadSignature {
        activation_dtype,
        hidden_size,
        fused_hidden_size,
        draft_vocab_size,
    };
    let io = Eagle3Io {
        embeds_input: embeds.name.clone(),
        fused_hidden_input: fused.name.clone(),
        recycled_hidden_input: recycled.name.clone(),
        mask_input: input("attention_mask").map(|info| info.name.clone()),
        position_input: input("position_ids").map(|info| info.name.clone()),
        logits_output: logits.name.clone(),
        hidden_output: hidden.name.clone(),
    };
    Ok(Some((signature, kv_pairs, io)))
}

fn infer_eagle3_kv_pairs(session: &(impl GraphIo + ?Sized)) -> Result<Vec<CachePair>> {
    let mut pairs = Vec::new();
    for output in session.outputs() {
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
        if !matches!(
            input.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(MobiusError::InvalidArgument(format!(
                "EAGLE-3 KV input '{}' must be Float32, Float16, or BFloat16, got {:?}",
                input.name, input.dtype
            )));
        }
        if input.shape.len() < 3 {
            return Err(MobiusError::InvalidArgument(format!(
                "EAGLE-3 KV input '{}' has unsupported shape {:?}",
                input.name, input.shape
            )));
        }
        pairs.push(CachePair {
            past: input.name.clone(),
            present: output.name.clone(),
            seq_axis: cache_axis("EAGLE", input, output)?,
            input: input.clone(),
        });
    }
    Ok(pairs)
}

fn last_positive_dim(shape: &[i64]) -> Option<usize> {
    shape
        .last()
        .filter(|&&dim| dim > 0)
        .and_then(|&dim| usize::try_from(dim).ok())
}

/// Graph bindings and cache policy for the Eagle3 head.
#[derive(Debug, Clone)]
pub struct Eagle3DecodeOptions {
    /// Internal draft-cache strategy.
    pub kv_mode: nxrt_metadata::ProposalCacheMode,
    /// Leading batch axis for activation and cache tensors in this proposal ABI.
    /// The speculative proposer currently admits one sequence; all remaining
    /// cache geometry is resolved independently from each declared tensor.
    pub batch_size: i64,
}

impl Default for Eagle3DecodeOptions {
    fn default() -> Self {
        Self {
            kv_mode: nxrt_metadata::ProposalCacheMode::HiddenThreaded,
            batch_size: 1,
        }
    }
}

impl Eagle3HeadSignature {
    /// Inspect graph geometry without retaining port bindings or creating an executor.
    pub fn detect(graph: &(impl GraphIo + ?Sized)) -> Result<Option<Self>> {
        Ok(detect_eagle3_head(graph)?.map(|(signature, _, _)| signature))
    }
}
