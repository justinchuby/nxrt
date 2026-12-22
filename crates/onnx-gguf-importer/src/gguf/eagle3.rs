//! GGUF EAGLE-3 speculative sidecar parser (`general.architecture = "eagle3"`).
//!
//! Matches `llama.cpp/src/models/eagle3.cpp`: 3 target hidden tap layers fused
//! by `fc.weight` (optionally preceded by `enc.output_norm.weight` when
//! `norm_before_fc` is set), 1 decoder layer with `2 * hidden` concatenated
//! `(embd_norm, g_norm)` Q/K/V projections, optional `d2t` reduced-vocabulary
//! mapping, and zero-copy sharing of omitted `token_embd.weight`/`output.weight`
//! from the companion trunk GGUF.

use std::collections::BTreeSet;

use nxrt_ir::DataType;
use nxrt_loader::{GgufIndex, GgufMetadataValue, GgufTensorMetadata};

use super::CompanionAliases;
use crate::{
    MobiusError, Result,
    component::TensorBinding,
    models::eagle3::{
        BuiltEagle3Models, Eagle3Facts, Eagle3LayerRoles, Eagle3Metadata, Eagle3Roles,
    },
};

fn invalid(what: impl AsRef<str>, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("EAGLE-3 GGUF {}: {detail}", what.as_ref()))
}

/// Source-side obligations, not part of the EAGLE-3 computation.
pub struct Eagle3Source {
    pub aliases: CompanionAliases,
    pub has_d2t: bool,
}

fn to_binding(name: &str, t: &GgufTensorMetadata, allow_int: bool) -> Result<TensorBinding> {
    let logical = t.decoded_shape.as_ref().unwrap_or(&t.storage.shape).clone();
    if logical.is_empty() || logical.iter().any(|&d| d == 0 || i64::try_from(d).is_err()) {
        return Err(invalid(
            name,
            format!("invalid logical shape {logical:?}; expected positive INT64 dimensions"),
        ));
    }
    if !allow_int && t.packed_format.is_none() && !t.storage.dtype.is_float() {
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

fn meta_bool_opt(index: &GgufIndex<'_>, key: &str) -> Result<bool> {
    match index.metadata.get(key) {
        None => Ok(false),
        Some(GgufMetadataValue::Bool(b)) => Ok(*b),
        Some(other) => Err(invalid(key, format!("expected bool, got {other:?}"))),
    }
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
            Ok(out)
        }
        Some(other) => Err(invalid(key, format!("expected array, got {other:?}"))),
        None => Err(invalid(key, "required metadata array missing")),
    }
}

pub(super) fn from_indices(
    index: &GgufIndex<'_>,
    trunk_index: Option<&GgufIndex<'_>>,
    max_tensors: usize,
) -> Result<(Eagle3Facts, Eagle3Source)> {
    let arch = match index.metadata.get("general.architecture") {
        Some(GgufMetadataValue::String(s)) => *s,
        other => {
            return Err(invalid(
                "general.architecture",
                format!("expected string \"eagle3\", got {other:?}"),
            ));
        }
    };
    if arch != "eagle3" {
        return Err(invalid(
            "general.architecture",
            format!("expected \"eagle3\", got {arch:?}"),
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

    let num_layers = meta_usize(index, "eagle3.block_count")?;
    if num_layers != 1 {
        return Err(invalid(
            "eagle3.block_count",
            format!("EAGLE-3 requires exactly 1 decoder layer, got {num_layers}"),
        ));
    }
    let hidden_size = meta_usize(index, "eagle3.embedding_length")?;
    let target_hidden_size =
        meta_usize_opt(index, "eagle3.target_hidden_size")?.unwrap_or(hidden_size);
    let ffn_size = meta_usize(index, "eagle3.feed_forward_length")?;
    let num_heads = meta_usize(index, "eagle3.attention.head_count")?;
    let num_kv_heads = meta_usize(index, "eagle3.attention.head_count_kv")?;
    if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
        return Err(invalid(
            "eagle3.attention.head_count",
            format!("invalid GQA heads {num_heads} / kv_heads {num_kv_heads}"),
        ));
    }
    let key_len =
        meta_usize_opt(index, "eagle3.attention.key_length")?.unwrap_or(hidden_size / num_heads);
    let val_len = meta_usize_opt(index, "eagle3.attention.value_length")?.unwrap_or(key_len);
    if key_len == 0 || key_len != val_len {
        return Err(invalid(
            "eagle3.attention.key_length",
            format!(
                "EAGLE-3 requires matching key_length ({key_len}) and value_length ({val_len})"
            ),
        ));
    }
    let head_dim = key_len;
    let rope_dim = meta_usize_opt(index, "eagle3.rope.dimension_count")?.unwrap_or(head_dim);
    if rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
        return Err(invalid(
            "eagle3.rope.dimension_count",
            format!("invalid rope_dim {rope_dim} for head_dim {head_dim}"),
        ));
    }
    let rope_base = meta_f64_opt(index, "eagle3.rope.freq_base")?.unwrap_or(1_000_000.0);
    let rms_epsilon =
        meta_f64_opt(index, "eagle3.attention.layer_norm_rms_epsilon")?.unwrap_or(1e-6) as f32;
    let norm_before_residual = meta_bool_opt(index, "eagle3.norm_before_residual")?;
    let norm_before_fc = meta_bool_opt(index, "eagle3.norm_before_fc")?;

    let target_layers = meta_usize_array(index, "eagle3.target_layers")
        .or_else(|_| meta_usize_array(index, "eagle3.extract_layers"))?
        .try_into()
        .map_err(|target_layers: Vec<usize>| {
            invalid(
                "eagle3.target_layers",
                format!("EAGLE-3 requires exactly 3 target layers, got {target_layers:?}"),
            )
        })?;

    let mut used = BTreeSet::new();
    let (token_embd, shared_token_embd) = if let Some(meta) = index.tensors.get("token_embd.weight")
    {
        used.insert("token_embd.weight".to_owned());
        (to_binding("token_embd.weight", meta, false)?, false)
    } else {
        let trunk = trunk_index.ok_or_else(|| {
            invalid(
                "token_embd.weight",
                "EAGLE-3 sidecar omits token_embd.weight and requires its companion trunk GGUF",
            )
        })?;
        let meta = trunk.tensors.get("token_embd.weight").ok_or_else(|| {
            invalid(
                "token_embd.weight",
                "companion trunk GGUF is missing token_embd.weight",
            )
        })?;
        (to_binding("token_embd.weight", meta, false)?, true)
    };
    if token_embd.logical_shape.len() != 2 || token_embd.logical_shape[1] != hidden_size {
        return Err(invalid(
            "token_embd.weight",
            format!(
                "expected [target_vocab, {hidden_size}], got {:?}",
                token_embd.logical_shape
            ),
        ));
    }
    let target_vocab_size = token_embd.logical_shape[0];

    let d2t = if let Some(meta) = index.tensors.get("d2t") {
        used.insert("d2t".to_owned());
        let b = to_binding("d2t", meta, true)?;
        if b.logical_shape.len() != 1
            || !matches!(b.storage_dtype, DataType::Int32 | DataType::Int64)
        {
            return Err(invalid(
                "d2t",
                format!(
                    "expected 1D Int32/Int64 d2t table, got {:?} {:?}",
                    b.storage_dtype, b.logical_shape
                ),
            ));
        }
        Some(b)
    } else {
        None
    };
    let draft_vocab_size = d2t
        .as_ref()
        .map_or(target_vocab_size, |b| b.logical_shape[0]);

    let (output_head, shared_output_head, shared_tied_output_head) =
        if let Some(meta) = index.tensors.get("output.weight") {
            used.insert("output.weight".to_owned());
            (to_binding("output.weight", meta, false)?, false, false)
        } else {
            let trunk = trunk_index.ok_or_else(|| {
                invalid(
                    "output.weight",
                    "EAGLE-3 sidecar omits output.weight and requires its companion trunk GGUF",
                )
            })?;
            if let Some(meta) = trunk.tensors.get("output.weight") {
                (to_binding("output.weight", meta, false)?, true, false)
            } else if let Some(meta) = trunk.tensors.get("token_embd.weight") {
                if shared_token_embd {
                    (to_binding("token_embd.weight", meta, false)?, true, false)
                } else {
                    (
                        to_binding("trunk.tied_output.weight", meta, false)?,
                        true,
                        true,
                    )
                }
            } else {
                return Err(invalid(
                    "output.weight",
                    "companion trunk GGUF is missing output.weight",
                ));
            }
        };
    if output_head.logical_shape != [draft_vocab_size, hidden_size] {
        return Err(invalid(
            "output.weight",
            format!(
                "expected [{draft_vocab_size}, {hidden_size}], got {:?}",
                output_head.logical_shape
            ),
        ));
    }

    let mut req_sidecar = |name: &str| -> Result<TensorBinding> {
        let meta = index
            .tensors
            .get(name)
            .ok_or_else(|| invalid(name, "required EAGLE-3 tensor missing"))?;
        let b = to_binding(name, meta, false)?;
        used.insert(name.to_owned());
        Ok(b)
    };

    let fc = req_sidecar("fc.weight")?;
    let enc_output_norm = if norm_before_fc {
        Some(req_sidecar("enc.output_norm.weight")?)
    } else {
        None
    };
    let output_norm = req_sidecar("output_norm.weight")?;
    let layer = Eagle3LayerRoles {
        attn_norm: req_sidecar("blk.0.attn_norm.weight")?,
        attn_norm_2: req_sidecar("blk.0.attn_norm_2.weight")?,
        attn_q: req_sidecar("blk.0.attn_q.weight")?,
        attn_k: req_sidecar("blk.0.attn_k.weight")?,
        attn_v: req_sidecar("blk.0.attn_v.weight")?,
        attn_output: req_sidecar("blk.0.attn_output.weight")?,
        ffn_norm: req_sidecar("blk.0.ffn_norm.weight")?,
        ffn_gate: req_sidecar("blk.0.ffn_gate.weight")?,
        ffn_up: req_sidecar("blk.0.ffn_up.weight")?,
        ffn_down: req_sidecar("blk.0.ffn_down.weight")?,
    };
    if index.tensors.contains_key("blk.0.rope_freqs.weight")
        || index.tensors.contains_key("rope_freqs.weight")
    {
        return Err(invalid(
            "rope_freqs.weight",
            "EAGLE-3 custom rope_freqs scaling factors are not yet implemented; supply an unscaled RoPE EAGLE-3 GGUF",
        ));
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
                "unconsumed EAGLE-3 GGUF tensor(s): {:?}",
                &unused[..unused.len().min(6)]
            ),
        ));
    }

    let facts = Eagle3Facts::new(
        Eagle3Metadata {
            hidden_size,
            target_hidden_size,
            ffn_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_dim,
            rope_base,
            rms_epsilon,
            norm_before_residual,
            target_vocab_size,
            draft_vocab_size,
            target_layers,
        },
        Eagle3Roles {
            token_embd,
            output_head,
            fc,
            enc_output_norm,
            output_norm,
            layer,
        },
    )?;
    Ok((
        facts,
        Eagle3Source {
            has_d2t: d2t.is_some(),
            aliases: CompanionAliases {
                shared_token_embd,
                shared_output_head,
                shared_tied_output_head,
            },
        },
    ))
}

/// The caller only opens the trunk group if a decoder weight is shared.
pub fn needs_trunk(index: &GgufIndex<'_>) -> bool {
    !index.tensors.contains_key("token_embd.weight") || !index.tensors.contains_key("output.weight")
}

fn tap_slots(required: &[usize], exported: &[usize]) -> Result<[usize; 3]> {
    if required.len() != 3 {
        return Err(invalid("target_layers", "expected three layers"));
    }
    let mut slots = [0; 3];
    for (slot, layer) in slots.iter_mut().zip(required) {
        *slot = exported.iter().position(|l| l == layer).ok_or_else(|| {
            invalid(
                "target_layers",
                format!("required layer {layer} missing from exported taps {exported:?}"),
            )
        })?;
    }
    Ok(slots)
}

/// Validate byte size before allocation and never truncate a target token ID.
fn decode_table(dtype: DataType, data: &[u8], draft: usize, target: usize) -> Result<Vec<u32>> {
    let width = match dtype {
        DataType::Int32 => 4,
        DataType::Int64 => 8,
        _ => return Err(invalid("d2t", format!("unsupported dtype {dtype:?}"))),
    };
    if draft == 0 || draft.checked_mul(width) != Some(data.len()) {
        return Err(invalid(
            "d2t",
            "table length does not match draft vocabulary",
        ));
    }
    data.chunks_exact(width)
        .enumerate()
        .map(|(idx, chunk)| {
            let raw = if width == 4 {
                i64::from(i32::from_le_bytes(
                    chunk.try_into().expect("four-byte chunk"),
                ))
            } else {
                i64::from_le_bytes(chunk.try_into().expect("eight-byte chunk"))
            };
            u32::try_from(raw)
                .ok()
                .filter(|&v| (v as usize) < target)
                .ok_or_else(|| {
                    invalid(
                        "d2t",
                        format!("entry {idx} = {raw} outside target vocabulary {target}"),
                    )
                })
        })
        .collect()
}

impl Eagle3Source {
    /// Map the encoder concatenation order to the paired trunk's union layout.
    pub fn trunk_slots(&self, metadata: &Eagle3Metadata, exported: &[usize]) -> Result<[usize; 3]> {
        tap_slots(&metadata.target_layers, exported)
    }

    /// Resolve optional draft-to-target IDs from the admitted sidecar.
    pub fn draft_to_target(
        &self,
        group: &nxrt_loader::AdmittedGgufGroup<'_>,
        metadata: &Eagle3Metadata,
    ) -> Result<Option<Vec<u32>>> {
        if !self.has_d2t {
            return Ok(None);
        }
        let view = group.tensor_view("d2t").map_err(|e| invalid("d2t", e))?;
        decode_table(
            view.dtype,
            view.data,
            metadata.draft_vocab_size,
            metadata.target_vocab_size,
        )
        .map(Some)
    }
    /// Resolve decoder aliases in the same shard order as the admitted sources.
    pub fn decoder_files(
        &self,
        model: &BuiltEagle3Models,
        eagle_group: &nxrt_loader::AdmittedGgufGroup<'_>,
        trunk_group: Option<&nxrt_loader::AdmittedGgufGroup<'_>>,
    ) -> Vec<nxrt_loader::KeyedWeightFile> {
        let dec_binding_names: BTreeSet<&str> = model
            .decoder_bindings
            .iter()
            .map(|b| b.name.as_str())
            .collect();
        let mut dec_keyed = Vec::new();
        for (pos, mut kf) in eagle_group.keyed_files().into_iter().enumerate() {
            let member_ordinal = eagle_group.index().source_order[pos];
            for (name, &ord) in &eagle_group.index().tensor_sources {
                if ord == member_ordinal && dec_binding_names.contains(name.as_str()) {
                    kf = kf.rename(name.clone(), name.clone());
                }
            }
            dec_keyed.push(kf);
        }
        if let Some(tg) = trunk_group {
            let tied_ord = if self.aliases.shared_tied_output_head {
                tg.index().tensor_sources.get("token_embd.weight").copied()
            } else {
                None
            };
            for (pos, mut kf) in tg.keyed_files().into_iter().enumerate() {
                let member_ordinal = tg.index().source_order[pos];
                if tied_ord == Some(member_ordinal) {
                    kf = kf.rename("token_embd.weight", "trunk.tied_output.weight");
                }
                dec_keyed.push(kf);
            }
        }

        dec_keyed
    }
}

#[cfg(test)]
mod companion_tests {
    use super::*;
    #[test]
    fn tap_order_and_missing_layer() {
        assert_eq!(tap_slots(&[7, 2, 4], &[2, 4, 6, 7]).unwrap(), [3, 0, 1]);
        assert!(tap_slots(&[7, 2, 4], &[2, 4, 6]).is_err());
        assert!(tap_slots(&[2], &[2]).is_err());
    }
    #[test]
    fn map_both_integer_widths_and_reject_bad_entries() {
        let data = [3i32, 0, 1]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(
            decode_table(DataType::Int32, &data, 3, 4).unwrap(),
            [3, 0, 1]
        );
        assert_eq!(
            decode_table(DataType::Int64, &1i64.to_le_bytes(), 1, 2).unwrap(),
            [1]
        );
        for bad in [-1i64, 4, i64::MAX] {
            assert!(decode_table(DataType::Int64, &bad.to_le_bytes(), 1, 4).is_err());
        }
        assert!(decode_table(DataType::Int32, &data, usize::MAX, 4).is_err());
        assert!(decode_table(DataType::Int32, &data[..11], 3, 4).is_err());
        assert!(decode_table(DataType::Float32, &data, 3, 4).is_err());
    }
}
