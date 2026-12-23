//! DFlash2 speculative sidecar GGUF parser (`general.architecture = "dflash"`).
//!
//! Validates all DFlash2 metadata and tensor roles directly against the GGUF
//! header without touching tensor payloads. When the sidecar omits
//! `token_embd.weight` or `output.weight` (as in `dflash-Qwen4-35B-A3B-Q8_0.gguf`),
//! those roles are resolved zero-copy from the companion trunk GGUF index.

use std::collections::{BTreeMap, BTreeSet};

use nxrt_ir::DataType;
use nxrt_loader::{GgufIndex, GgufMetadataValue, GgufTensorMetadata};

use super::CompanionAliases;
use crate::{
    MobiusError, Result,
    component::TensorBinding,
    models::dflash2::{
        DFlash2ConvRoles, DFlash2Facts, DFlash2LayerRoles, DFlash2Metadata, DFlash2Roles,
    },
};

fn invalid(what: impl AsRef<str>, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("DFlash2 GGUF {}: {detail}", what.as_ref()))
}

fn to_binding(name: &str, t: &GgufTensorMetadata) -> Result<TensorBinding> {
    let logical = t.decoded_shape.as_ref().unwrap_or(&t.storage.shape).clone();
    if logical.is_empty() || logical.iter().any(|&d| d == 0 || i64::try_from(d).is_err()) {
        return Err(invalid(
            name,
            format!("invalid logical shape {logical:?}; expected positive INT64 dimensions"),
        ));
    }
    if t.packed_format.is_none() && !t.storage.dtype.is_float() {
        return Err(invalid(
            name,
            format!(
                "unsupported non-float unpacked storage dtype {:?}",
                t.storage.dtype
            ),
        ));
    }
    Ok(TensorBinding {
        name: name.to_owned(),
        storage_dtype: t.storage.dtype,
        storage_shape: t.storage.shape.clone(),
        logical_shape: logical,
        packed_format: t.packed_format.map(str::to_owned),
    })
}

/// GGUF exporters may pad a role with outer unit axes. Trim only to the role's
/// rank; `DFlash2Facts::new` then checks its exact dimensions.
fn role(name: &str, t: &GgufTensorMetadata, rank: usize) -> Result<TensorBinding> {
    let mut binding = to_binding(name, t)?;
    binding.trim_leading_singletons(rank);
    Ok(binding)
}

fn validate_vocabulary(
    index: &GgufIndex<'_>,
    trunk: &GgufIndex<'_>,
    vocab_size: usize,
) -> Result<()> {
    use GgufMetadataValue as M;
    for (key, required) in [
        ("tokenizer.ggml.tokens", true),
        ("tokenizer.ggml.token_type", false),
        ("tokenizer.ggml.merges", false),
    ] {
        let error = || {
            invalid(
                key,
                "DFlash2 and trunk token inventories differ; use a drafter with the trunk's exact token ID mapping",
            )
        };
        let (a, b) = match (index.metadata.get(key), trunk.metadata.get(key)) {
            (Some(M::Array(a)), Some(M::Array(b))) => (a, b),
            (None, None) if !required => continue,
            _ => return Err(error()),
        };
        if a.len() != b.len()
            || a.element_type() != b.element_type()
            || (required && a.len() != vocab_size)
        {
            return Err(error());
        }
        for (x, y) in a.iter().zip(b.iter()) {
            let equal = match (
                super::metadata_entry(key, x)?,
                super::metadata_entry(key, y)?,
            ) {
                (M::String(x), M::String(y)) => x == y,
                (M::Int32(x), M::Int32(y)) => x == y,
                (M::Uint32(x), M::Uint32(y)) => x == y,
                _ => false,
            };
            if !equal {
                return Err(error());
            }
        }
    }
    Ok(())
}

/// NVFP4 projections may carry one scalar F32 `<stem>.scale` output multiplier.
fn output_scale(index: &GgufIndex<'_>, weight: &str) -> Result<Option<TensorBinding>> {
    let Some(stem) = weight.strip_suffix(".weight") else {
        return Ok(None);
    };
    let name = format!("{stem}.scale");
    index
        .tensors
        .get(&name)
        .map(|meta| role(&name, meta, 1))
        .transpose()
}

fn meta_usize(index: &GgufIndex<'_>, key: &str) -> Result<usize> {
    match index.metadata.get(key) {
        Some(GgufMetadataValue::Uint32(v)) => Ok(*v as usize),
        Some(GgufMetadataValue::Uint64(v)) => {
            usize::try_from(*v).map_err(|_| invalid(key, "value overflows usize"))
        }
        Some(GgufMetadataValue::Int32(v)) if *v >= 0 => Ok(*v as usize),
        Some(GgufMetadataValue::Int64(v)) if *v >= 0 => {
            usize::try_from(*v).map_err(|_| invalid(key, "value overflows usize"))
        }
        Some(other) => Err(invalid(
            key,
            format!("expected unsigned integer, got {other:?}"),
        )),
        None => Err(invalid(key, "required metadata key missing")),
    }
}

fn meta_usize_opt(index: &GgufIndex<'_>, key: &str) -> Result<Option<usize>> {
    if !index.metadata.contains_key(key) {
        return Ok(None);
    }
    meta_usize(index, key).map(Some)
}

fn meta_f64_opt(index: &GgufIndex<'_>, key: &str) -> Result<Option<f64>> {
    match index.metadata.get(key) {
        None => Ok(None),
        Some(GgufMetadataValue::Float32(v)) if v.is_finite() => Ok(Some(f64::from(*v))),
        Some(GgufMetadataValue::Float64(v)) if v.is_finite() => Ok(Some(*v)),
        Some(other) => Err(invalid(
            key,
            format!("expected finite float, got {other:?}"),
        )),
    }
}

fn meta_usize_array(index: &GgufIndex<'_>, key: &str) -> Result<Vec<usize>> {
    match index.metadata.get(key) {
        Some(GgufMetadataValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                let val = item.map_err(|e| invalid(key, format!("invalid array element: {e}")))?;
                let v =
                    match val {
                        GgufMetadataValue::Uint32(v) => v as usize,
                        GgufMetadataValue::Uint64(v) => usize::try_from(v)
                            .map_err(|_| invalid(key, "element overflows usize"))?,
                        GgufMetadataValue::Int32(v) if v >= 0 => v as usize,
                        GgufMetadataValue::Int64(v) if v >= 0 => usize::try_from(v)
                            .map_err(|_| invalid(key, "element overflows usize"))?,
                        other => {
                            return Err(invalid(
                                key,
                                format!("expected integer array element, got {other:?}"),
                            ));
                        }
                    };
                out.push(v);
            }
            if out.is_empty() {
                return Err(invalid(key, "array must not be empty"));
            }
            Ok(out)
        }
        Some(other) => Err(invalid(key, format!("expected array, got {other:?}"))),
        None => Err(invalid(key, "required metadata array missing")),
    }
}

/// Parse a DFlash2 GGUF index, resolving omitted `token_embd.weight` /
/// `output.weight` from `trunk_index` when supplied.
pub(super) fn from_indices(
    index: &GgufIndex<'_>,
    trunk_index: Option<&GgufIndex<'_>>,
    max_layers: usize,
    max_tensors: usize,
) -> Result<(DFlash2Facts, CompanionAliases)> {
    let arch = match index.metadata.get("general.architecture") {
        Some(GgufMetadataValue::String(s)) => *s,
        other => {
            return Err(invalid(
                "general.architecture",
                format!("expected string \"dflash\", got {other:?}"),
            ));
        }
    };
    if arch != "dflash" {
        return Err(invalid(
            "general.architecture",
            format!("expected \"dflash\", got {arch:?}"),
        ));
    }
    if index.tensors.len() > max_tensors {
        return Err(invalid(
            "tensors",
            format!(
                "tensor count {} exceeds limit {max_tensors}",
                index.tensors.len()
            ),
        ));
    }

    let num_layers = meta_usize(index, "dflash.block_count")?;
    if num_layers == 0 || num_layers > max_layers {
        return Err(invalid(
            "dflash.block_count",
            format!("layer count {num_layers} out of 1..={max_layers}"),
        ));
    }
    let hidden_size = meta_usize(index, "dflash.embedding_length")?;
    let ffn_size = meta_usize(index, "dflash.feed_forward_length")?;
    let num_heads = meta_usize(index, "dflash.attention.head_count")?;
    let num_kv_heads = meta_usize(index, "dflash.attention.head_count_kv")?;
    if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
        return Err(invalid(
            "dflash.attention.head_count",
            format!("invalid GQA heads {num_heads} / kv_heads {num_kv_heads}"),
        ));
    }
    let key_len =
        meta_usize_opt(index, "dflash.attention.key_length")?.unwrap_or(hidden_size / num_heads);
    let val_len = meta_usize_opt(index, "dflash.attention.value_length")?.unwrap_or(key_len);
    if key_len == 0 || key_len != val_len {
        return Err(invalid(
            "dflash.attention.key_length",
            format!(
                "DFlash2 requires matching key_length ({key_len}) and value_length ({val_len})"
            ),
        ));
    }
    let head_dim = key_len;
    let rope_dim = meta_usize_opt(index, "dflash.rope.dimension_count")?.unwrap_or(head_dim);
    if rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
        return Err(invalid(
            "dflash.rope.dimension_count",
            format!("invalid rope_dim {rope_dim} for head_dim {head_dim}"),
        ));
    }
    let rope_base = meta_f64_opt(index, "dflash.rope.freq_base")?.unwrap_or(10_000_000.0);
    let rms_epsilon =
        meta_f64_opt(index, "dflash.attention.layer_norm_rms_epsilon")?.unwrap_or(1e-6) as f32;
    let block_size = meta_usize(index, "dflash.block_size")?;
    if !(2..=16).contains(&block_size) {
        return Err(invalid(
            "dflash.block_size",
            format!("unsupported block_size {block_size} (expected 2..=16)"),
        ));
    }
    let conv_kernel_size = meta_usize(index, "dflash.conv_kernel_size")?;
    let conv_group_size = meta_usize(index, "dflash.conv_group_size")?;
    if conv_kernel_size == 0 || conv_group_size == 0 || hidden_size % conv_group_size != 0 {
        return Err(invalid(
            "dflash.conv_group_size",
            format!(
                "hidden_size ({hidden_size}) must be divisible by conv_group_size ({conv_group_size}) with positive conv_kernel_size ({conv_kernel_size})"
            ),
        ));
    }
    let selector_rank = meta_usize(index, "dflash.selector_rank")?;
    let selector_top_k = meta_usize(index, "dflash.selector_top_k")?;
    if selector_rank == 0 || selector_top_k == 0 || selector_top_k > 64 {
        return Err(invalid(
            "dflash.selector_top_k",
            format!("invalid selector rank={selector_rank}, top_k={selector_top_k}"),
        ));
    }
    let logit_scale = meta_f64_opt(index, "dflash.logit_scale")?.unwrap_or(1.0) as f32;
    let sliding_window = meta_usize_opt(index, "dflash.attention.sliding_window")?.unwrap_or(2048);
    if sliding_window == 0 {
        return Err(invalid(
            "dflash.attention.sliding_window",
            "sliding_window must be positive",
        ));
    }
    let causal_attn = match index.metadata.get("dflash.attention.causal") {
        None => false,
        Some(GgufMetadataValue::Bool(b)) => *b,
        Some(other) => {
            return Err(invalid(
                "dflash.attention.causal",
                format!("expected bool, got {other:?}"),
            ));
        }
    };
    let mask_token_id_usize = meta_usize(index, "tokenizer.ggml.mask_token_id")?;
    let mask_token_id = u32::try_from(mask_token_id_usize).map_err(|_| {
        invalid(
            "tokenizer.ggml.mask_token_id",
            "mask token id overflows u32",
        )
    })?;
    let target_layers = meta_usize_array(index, "dflash.target_layers")?;

    let mut used = BTreeSet::new();

    let (token_embd, shared_token_embd) = if let Some(meta) = index.tensors.get("token_embd.weight")
    {
        used.insert("token_embd.weight".to_owned());
        (role("token_embd.weight", meta, 2)?, false)
    } else {
        let trunk = trunk_index.ok_or_else(|| {
            invalid(
                "token_embd.weight",
                "DFlash2 sidecar omits token_embd.weight and requires its companion trunk GGUF",
            )
        })?;
        let meta = trunk.tensors.get("token_embd.weight").ok_or_else(|| {
            invalid(
                "token_embd.weight",
                "companion trunk GGUF is missing token_embd.weight",
            )
        })?;
        (role("token_embd.weight", meta, 2)?, true)
    };
    if token_embd.logical_shape.len() != 2 || token_embd.logical_shape[1] != hidden_size {
        return Err(invalid(
            "token_embd.weight",
            format!(
                "expected [vocab, {hidden_size}], got {:?}",
                token_embd.logical_shape
            ),
        ));
    }
    let vocab_size = token_embd.logical_shape[0];
    if let Some(trunk) = trunk_index {
        validate_vocabulary(index, trunk, vocab_size)?;
    }

    let (output_head, shared_output_head, shared_tied_output_head) =
        if let Some(meta) = index.tensors.get("output.weight") {
            used.insert("output.weight".to_owned());
            (role("output.weight", meta, 2)?, false, false)
        } else {
            let trunk = trunk_index.ok_or_else(|| {
                invalid(
                    "output.weight",
                    "DFlash2 sidecar omits output.weight and requires its companion trunk GGUF",
                )
            })?;
            if let Some(meta) = trunk.tensors.get("output.weight") {
                (role("output.weight", meta, 2)?, true, false)
            } else if let Some(meta) = trunk.tensors.get("token_embd.weight") {
                if shared_token_embd {
                    // Both embedding and tied head come from the trunk's single `token_embd.weight`.
                    (role("token_embd.weight", meta, 2)?, true, false)
                } else {
                    // Sidecar owns `token_embd.weight`: use a distinct initializer name for the borrowed trunk head.
                    (role("trunk.tied_output.weight", meta, 2)?, true, true)
                }
            } else {
                return Err(invalid(
                    "output.weight",
                    "companion trunk GGUF is missing output.weight",
                ));
            }
        };
    if output_head.logical_shape != [vocab_size, hidden_size] {
        return Err(invalid(
            "output.weight",
            format!(
                "expected [{vocab_size}, {hidden_size}], got {:?}",
                output_head.logical_shape
            ),
        ));
    }

    let mut req_sidecar = |name: &str, rank: usize| -> Result<TensorBinding> {
        let meta = index
            .tensors
            .get(name)
            .ok_or_else(|| invalid(name, "required DFlash2 tensor missing"))?;
        let b = role(name, meta, rank)?;
        used.insert(name.to_owned());
        Ok(b)
    };

    let fc = req_sidecar("fc.weight", 2)?;
    let enc_output_norm = req_sidecar("enc.output_norm.weight", 1)?;
    let output_norm = req_sidecar("output_norm.weight", 1)?;
    let selector_hidden = req_sidecar("selector_hidden.weight", 2)?;
    let selector_predecessor = req_sidecar("selector_predecessor.weight", 2)?;
    let selector_successor = req_sidecar("selector_successor.weight", 2)?;

    let mut layers = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let p = |suffix: &str| format!("blk.{i}.{suffix}");
        let attn_norm = req_sidecar(&p("attn_norm.weight"), 1)?;
        let attn_q = req_sidecar(&p("attn_q.weight"), 2)?;
        let attn_k = req_sidecar(&p("attn_k.weight"), 2)?;
        let attn_v = req_sidecar(&p("attn_v.weight"), 2)?;
        let attn_output = req_sidecar(&p("attn_output.weight"), 2)?;
        let attn_q_norm = req_sidecar(&p("attn_q_norm.weight"), 1)?;
        let attn_k_norm = req_sidecar(&p("attn_k_norm.weight"), 1)?;
        let attn_conv = if index.tensors.contains_key(&p("attn_conv_proj.weight")) {
            let base = req_sidecar(&p("attn_conv_base"), 3)?;
            let proj = req_sidecar(&p("attn_conv_proj.weight"), 2)?;
            if base.storage_dtype != DataType::Float32 || base.packed_format.is_some() {
                return Err(invalid(
                    &base.name,
                    "expected plain F32 attn_conv_base tensor",
                ));
            }
            Some(DFlash2ConvRoles { base, proj })
        } else {
            None
        };
        let ffn_norm = req_sidecar(&p("ffn_norm.weight"), 1)?;
        let ffn_gate = req_sidecar(&p("ffn_gate.weight"), 2)?;
        let ffn_up = req_sidecar(&p("ffn_up.weight"), 2)?;
        let ffn_down = req_sidecar(&p("ffn_down.weight"), 2)?;
        let ffn_conv = if index.tensors.contains_key(&p("ffn_conv_proj.weight")) {
            let base = req_sidecar(&p("ffn_conv_base"), 3)?;
            let proj = req_sidecar(&p("ffn_conv_proj.weight"), 2)?;
            if base.storage_dtype != DataType::Float32 || base.packed_format.is_some() {
                return Err(invalid(
                    &base.name,
                    "expected plain F32 ffn_conv_base tensor",
                ));
            }
            Some(DFlash2ConvRoles { base, proj })
        } else {
            None
        };
        layers.push(DFlash2LayerRoles {
            attn_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            attn_q_norm,
            attn_k_norm,
            attn_conv,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            ffn_conv,
        });
    }

    let mut output_scales = BTreeMap::new();
    let mut add_scale = |weight: &TensorBinding| -> Result<()> {
        if weight.packed_format.as_deref() != Some("gguf:nvfp4")
            || output_scales.contains_key(&weight.name)
        {
            return Ok(());
        }
        let borrowed = shared_output_head && weight.name == output_head.name;
        let scale = if borrowed {
            let trunk = trunk_index.expect("a borrowed head has its trunk index");
            let source = if shared_tied_output_head {
                "token_embd.weight"
            } else {
                weight.name.as_str()
            };
            output_scale(trunk, source)?
        } else {
            output_scale(index, &weight.name)?
        };
        if let Some(scale) = scale {
            if !borrowed {
                used.insert(scale.name.clone());
            }
            output_scales.insert(weight.name.clone(), scale);
        }
        Ok(())
    };
    for weight in [&fc, &output_head, &selector_hidden] {
        add_scale(weight)?;
    }
    for l in &layers {
        for weight in [
            &l.attn_q,
            &l.attn_k,
            &l.attn_v,
            &l.attn_output,
            &l.ffn_gate,
            &l.ffn_up,
            &l.ffn_down,
        ]
        .into_iter()
        .chain(
            [&l.attn_conv, &l.ffn_conv]
                .into_iter()
                .flatten()
                .map(|c| &c.proj),
        ) {
            add_scale(weight)?;
        }
    }

    let unused: Vec<&String> = index
        .tensors
        .keys()
        .filter(|name| !used.contains(name.as_str()))
        .collect();
    if !unused.is_empty() {
        return Err(invalid(
            "tensors",
            format!(
                "unconsumed DFlash2 GGUF tensor(s): {:?}",
                &unused[..unused.len().min(6)]
            ),
        ));
    }

    let facts = DFlash2Facts::new(
        DFlash2Metadata {
            num_layers,
            hidden_size,
            ffn_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_dim,
            rope_base,
            rms_epsilon,
            block_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            logit_scale,
            sliding_window,
            causal_attn,
            mask_token_id,
            vocab_size,
            target_layers,
        },
        DFlash2Roles {
            token_embd,
            output_head,
            fc,
            enc_output_norm,
            output_norm,
            selector_hidden,
            selector_predecessor,
            selector_successor,
            layers,
            output_scales,
        },
    )?;
    Ok((
        facts,
        CompanionAliases {
            shared_token_embd,
            shared_output_head,
            shared_tied_output_head,
        },
    ))
}
