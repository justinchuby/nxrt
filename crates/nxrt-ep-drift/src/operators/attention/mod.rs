use std::{
    ffi::c_void,
    sync::{Arc, Mutex},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Node, Shape};

use super::{Backend, DeviceGraph, bhwc, checked_dims, diagnostic};

mod append;
pub(crate) mod indexed;
pub(super) mod lowering;

pub(super) struct Attention<'a> {
    inputs: &'a [Vec<usize>],
    outputs: Vec<Vec<usize>>,
    geometry: [i32; 16],
    mask: Option<[i32; 4]>,
    has_past: bool,
    external_cache: bool,
}

pub(super) struct AttentionSpec {
    q_heads: Option<usize>,
    kv_heads: Option<usize>,
    // Inclusive distance from the original query position. Causality is zero.
    right: Option<i64>,
    window: i32,
    scale: Option<f32>,
    softcap: f32,
    mask_present: bool,
    has_past: bool,
    external_cache: bool,
    present: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FlatCache {
    Float32,
    PackedF16,
    PackedF8E4M3,
}

impl AttentionSpec {
    // When the entire bank is valid for every row, the first causal query
    // starts K-Q positions into the bank. Encode that offset as lookahead.
    pub(crate) fn fold_full_lengths(&mut self, shapes: &[Vec<usize>], length: i64) -> bool {
        if !self.external_cache || self.window > 0 || self.right != Some(0) {
            return false;
        }
        let Some(plan) = self.geometry(shapes) else {
            return false;
        };
        let [_, _, _, queries, keys, ..] = plan.geometry;
        if queries > keys || length != i64::from(keys) {
            return false;
        }
        self.external_cache = false;
        self.right = Some(i64::from(keys - queries));
        true
    }

    pub(super) fn parse(node: &Node, opset: u64) -> Option<Self> {
        if node.op_type != "Attention"
            || !node.is_default_domain()
            || opset < 23
            || !matches!(node.outputs(), [Some(_)] | [Some(_), Some(_), Some(_)])
        {
            return None;
        }
        let [Some(_), Some(_), Some(_), ..] = node.inputs() else {
            return None;
        };
        if node.inputs().len() > 7 {
            return None;
        }
        let mask_present = node.inputs().get(3).is_some_and(Option::is_some);
        let has_past = node.inputs().get(4).is_some_and(Option::is_some);
        let external_cache = node.inputs().get(6).is_some_and(Option::is_some);
        if has_past != node.inputs().get(5).is_some_and(Option::is_some)
            || (external_cache && (opset < 24 || has_past || node.outputs().len() != 1))
        {
            return None;
        }

        let mut q_heads = None;
        let mut kv_heads = None;
        let mut causal = false;
        let bounds = nxrt_ep_api::attention_window::AttentionWindow::from_node(node, opset).ok()?;
        let mut scale = None;
        let mut softcap = 0.0f32;
        for (name, value) in &node.attributes {
            match name.as_str() {
                "q_num_heads" => q_heads = Some(usize::try_from(value.as_int()?).ok()?),
                "kv_num_heads" => kv_heads = Some(usize::try_from(value.as_int()?).ok()?),
                "is_causal" if matches!(value.as_int(), Some(0 | 1)) => {
                    causal = value.as_int()? == 1
                }
                "left_window_size" | "right_window_size" => {} // validated above
                "scale" => scale = Some(value.as_float()?),
                "softcap" => softcap = value.as_float()?,
                "softmax_precision" => {
                    nxrt_ir::storage_attention::validate_f32_softmax(node).ok()?
                }
                "qk_matmul_output_mode" if value.as_int() == Some(0) => {}
                _ => return None,
            }
        }
        if scale.is_some_and(|value| !value.is_finite() || value < 0.0)
            || !softcap.is_finite()
            || softcap < 0.0
        {
            return None;
        }
        let right = if causal { Some(0) } else { bounds.right };
        // The score shader counts the current key in its left window.
        let window = match bounds.left {
            Some(left) => i32::try_from(left).ok()?.checked_add(1)?,
            None => -1,
        };
        Some(Self {
            window,
            q_heads,
            kv_heads,
            right,
            scale,
            softcap,
            mask_present,
            has_past,
            external_cache,
            present: node.outputs().len() == 3,
        })
    }

    pub(super) fn supports(&self, shapes: &[Shape], types: &[DataType]) -> bool {
        let [q, k, v, ..] = shapes else {
            return false;
        };
        if !matches!(
            types,
            [DataType::Float32, DataType::Float32, DataType::Float32, ..]
        ) || (self.mask_present
            && (!matches!(types.get(3), Some(DataType::Bool | DataType::Float32))
                || shapes.get(3).is_none_or(|shape| shape.len() > 4)))
            || (self.has_past
                && (types.get(4..6) != Some(&[DataType::Float32, DataType::Float32])
                    || shapes
                        .get(4..6)
                        .is_none_or(|caches| caches.iter().any(|shape| shape.len() != 4))))
            || (self.external_cache
                && (types.get(6) != Some(&DataType::Int64)
                    || shapes.get(6).is_none_or(|shape| shape.len() != 1)))
        {
            return false;
        }
        self.data_rank()
            .is_some_and(|rank| q.len() == rank && k.len() == rank && v.len() == rank)
    }

    pub(crate) fn data_rank(&self) -> Option<usize> {
        match (self.q_heads, self.kv_heads) {
            (None, None) => Some(4),
            (Some(q), Some(kv)) if q != 0 && kv != 0 && q.is_multiple_of(kv) => Some(3),
            _ => None,
        }
    }

    pub(super) fn prepare(self, backend: Arc<Backend>) -> Box<dyn Kernel> {
        Box::new(DynamicAttention {
            spec: self,
            backend,
            graph: Mutex::new(None),
            append: Mutex::new(None),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_graph(
        &self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[Option<crate::drift::builder::Value>],
        shapes: &[Vec<usize>],
        bool_mask: bool,
        [flat_key, flat_value]: [Option<FlatCache>; 2],
        mask_limit: Option<crate::drift::builder::Value>,
        bounded_decode_keys: i32,
        metal_subgroup: bool,
    ) -> Result<Vec<crate::drift::builder::Value>> {
        let fail = || {
            EpError::KernelFailed("ML Drift whole-graph Attention needs concrete Q/K/V, an optional FP32 bias and paired cache inputs".into())
        };
        let geometry = self.geometry(shapes).ok_or_else(fail)?;
        let [
            batch,
            qh,
            kh,
            queries,
            keys,
            past,
            depth,
            vd,
            flags,
            scale,
            softcap,
            scalar,
            _,
            window,
            lookahead,
            _,
        ] = geometry.geometry;
        let right = (flags & 1 != 0).then_some(lookahead);
        let port = |slot: usize| inputs.get(slot).and_then(Option::as_ref).ok_or_else(fail);
        let bind =
            |builder: &mut crate::drift::builder::Builder, slot, heads, sequence, channels| {
                if flags & 4 != 0 && sequence > 1 && heads > 1 {
                    let value = builder.reshape(port(slot)?, [batch, sequence, heads, channels])?;
                    let value = builder.transpose(&value, [0, 2, 1, 3])?;
                    builder.reshape(&value, [1, batch * heads, sequence, channels])
                } else {
                    builder.reshape(port(slot)?, [1, batch * heads, sequence, channels])
                }
            };
        // ONNX lengths are bounded by the physical K extent, which fits i32.
        // The graph carries INT64 as pairs of words. For one lane the score
        // shader already reads only the low word of the first pair.
        let lengths = if self.external_cache {
            let words = port(6)?;
            if batch == 1 {
                Some(words.clone())
            } else {
                use crate::drift::builder::{Scalar, Tensor};
                let count = batch.checked_mul(2).ok_or_else(fail)?;
                let pairs = builder.reshape(words, [1, 1, 1, count])?;
                let source = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int4 lo = args.pairs.Read(0,0,2*slice);
  int4 hi = args.pairs.Read(0,0,min(2*slice+1,args.pairs.Slices()-1));
  args.output.Write(int4(lo.x,lo.z,hi.x,hi.z),0,0,slice);
}
"#;
                // SAFETY: two words per batch element, with the last packed read clamped.
                Some(
                    unsafe {
                        builder.shader(
                            source,
                            &[(c"pairs", &pairs)],
                            &[(c"output", Tensor::new([1, 1, 1, batch], Scalar::I32)?)],
                            None,
                            None,
                        )
                    }?[0]
                        .clone(),
                )
            }
        } else {
            None
        };
        let query = bind(builder, 0, qh, queries, depth)?;
        let mut key = if flat_key.is_some() {
            port(1)?.clone()
        } else {
            bind(builder, 1, kh, keys, depth)?
        };
        let mut value = if flat_value.is_some() {
            port(2)?.clone()
        } else {
            bind(builder, 2, kh, keys, vd)?
        };
        // For one query, every preceding token and the current token are
        // causal. Read the append directly in the split-K shader, avoiding
        // two full cache transposes and concatenations per step.
        let total = keys + past;
        if metal_subgroup
            && batch == 1
            && queries == 1
            && keys == 1
            && past > 0
            && !self.present
            && bool_mask
            && window <= 0
            && scalar == 0
            && f32::from_bits(softcap as u32) == 0.
            && total % 4 == 0
            && (260..=1_048_576).contains(&total)
            && (4..=512).contains(&depth)
            && depth % 4 == 0
            && (4..=512).contains(&vd)
            && vd % 4 == 0
            && matches!(geometry.mask,Some([1,1,1,n]) if n==total)
            && flat_key.is_none()
            && flat_value.is_none()
            && builder.supports_x_workgroup((((vd / 4 + 31) / 32) * 32) as u32)?
            && let Some(k_words) = kh.checked_mul(past).and_then(|n| n.checked_mul(depth))
            && let Some(v_words) = kh.checked_mul(past).and_then(|n| n.checked_mul(vd))
            && port(4)?.storage_view()?.shape() == [1, 1, 1, k_words]
            && port(5)?.storage_view()?.shape() == [1, 1, 1, v_words]
        {
            let mask = builder.reshape(port(3)?, [1, 1, 1, total])?;
            let out = lowering::score_softmax_value_decode_split_k(
                builder,
                query,
                port(4)?.storage_view()?,
                lowering::DecodeVisibility::Mask(mask),
                f32::from_bits(scale as u32),
                None,
                Some(([1, kh, total, depth], FlatCache::Float32)),
                port(5)?.storage_view()?,
                Some(([1, kh, total, vd], FlatCache::Float32)),
                Some((key, value)),
            )?;
            return Ok(vec![
                builder.reshape(&out, bhwc(&geometry.outputs[0]).ok_or_else(fail)?)?,
            ]);
        }
        let mask = geometry
            .mask
            .map(|[batches, heads, q, k]| {
                Ok::<_, EpError>(lowering::Bias {
                    tensor: builder.reshape(port(3)?, [1, batches * heads, q, k])?,
                    batches,
                    heads,
                    scalar: scalar != 0,
                    boolean: bool_mask,
                })
            })
            .transpose()?;
        let bound = bool_mask && queries == 1 && (128..=1_048_576).contains(&keys);
        let mask_limit = mask_limit.filter(|_| {
            bound
                && past == 0
                && batch == 1
                && matches!(geometry.mask, Some([1, 1, 1, width]) if width == keys)
        });
        let value_layout = flat_value.map(|storage| ([1, batch * kh, keys, vd], storage));
        let key_layout = flat_key.map(|storage| ([1, batch * kh, keys, depth], storage));
        let workspace = (((vd / 4 + 31) / 32) * 32) as u32;
        // Limit unbounded scans to 1 KiB. A shared bound can admit a larger
        // scratch row without scanning its invisible tail.
        let max_keys = if mask_limit.is_some() {
            bounded_decode_keys.max(1_048_576)
        } else {
            1_048_576
        };
        // Lengths describe a contiguous prefix, so these rows need no
        // mask scan. Allow 1 KiB for scores, 2 KiB for the staged query
        // and 1 KiB for workgroup reductions and alignment.
        let prefix = metal_subgroup
            && lengths.is_some()
            && mask.is_none()
            && queries <= 4
            && qh.checked_mul(queries).is_some()
            && right.is_none_or(|r| r == 0)
            && builder.max_workgroup_bytes()? >= 4096;
        let masked = lengths.is_none()
            && queries == 1
            && right.is_none()
            && bool_mask
            && matches!(geometry.mask, Some([1, 1, 1, width]) if width == keys);
        let fuse_scores = (prefix || masked)
            && metal_subgroup
            && batch == 1
            && past == 0
            && window <= 0
            && f32::from_bits(softcap as u32) == 0.0
            && scalar == 0
            && depth % 4 == 0
            && (4..=max_keys).contains(&keys)
            // Prefix kernels bound each token read by the live length,
            // including the last partial block. Mask scans visit whole blocks.
            && (prefix || keys % 4 == 0)
            && (4..=512).contains(&vd)
            && vd % 4 == 0
            && builder.supports_x_workgroup(workspace)?;
        let total_keys = keys + past;
        // bind folds batches into both head counts, preserving the GQA ratio.
        // Only use this layout for independent dense rows. Keep the existing
        // paired-row kernel for narrow batched values.
        let shared_tiles = metal_subgroup
            && window <= 0
            && batch > 1
            && mask.is_none()
            && right.is_none()
            && past == 0
            && !self.present
            && flat_key.is_none()
            && flat_value.is_none()
            && depth == vd
            && ((65..=128).contains(&depth) || (depth == 64 && keys < 256))
            && builder.supports_tensor_ops()?
            && crate::drift::graph::dense_float_tiles(
                [batch * qh, batch * kh, queries, keys, depth],
                builder.max_workgroup_bytes()?,
            );
        let flash_prefill = lengths.is_none()
            && metal_subgroup
            && (batch == 1 || shared_tiles)
            && queries >= 4
            && supports_prefill_window(
                window,
                queries,
                keys,
                past,
                mask.is_some(),
                flat_key.is_some() || flat_value.is_some(),
            )
            && f32::from_bits(softcap as u32) == 0.0
            && scalar == 0
            && depth % 4 == 0
            && (4..=512).contains(&depth)
            && total_keys > 0
            && (mask.is_none() || total_keys % 4 == 0)
            && (4..=512).contains(&vd)
            && vd % 4 == 0
            && ((bool_mask
                && right.is_none()
                && matches!(
                    geometry.mask,
                    Some([1, mh, mq, mk])
                        if (mh == 1 || mh == qh)
                            && (mq == 1 || mq == queries)
                            && mk == total_keys
                ))
                || mask.is_none())
            && builder.supports_x_workgroup(128)?;
        // A masked append can keep the physical history flat and read the
        // projected rows separately. Preserve the score and value reductions.
        let mut key_prefix = None;
        let mut value_prefix = None;
        if past > 0 {
            if !self.present
                && !flash_prefill
                && queries > 1
                && flat_key.is_none()
                && flat_value.is_none()
                && let Some(k) = lowering::flat_prefix(port(4)?, batch * kh, past, depth)?
                && let Some(v) = lowering::flat_prefix(port(5)?, batch * kh, past, vd)?
            {
                key_prefix = Some(k);
                value_prefix = Some(v);
            } else {
                let past_k = builder.reshape(port(4)?, [1, batch * kh, past, depth])?;
                let past_v = builder.reshape(port(5)?, [1, batch * kh, past, vd])?;
                key = builder.concat(&[past_k, key], 2)?;
                value = builder.concat(&[past_v, value], 2)?;
            }
        }
        let mut output = if fuse_scores {
            let visibility = match lengths {
                Some(lengths) => lowering::DecodeVisibility::Prefix {
                    lengths,
                    causal: right.is_some(),
                },
                None => lowering::DecodeVisibility::Mask(
                    mask.expect("fused decode needs a bool mask").tensor,
                ),
            };
            if keys > 256 {
                lowering::score_softmax_value_decode_split_k(
                    builder,
                    query,
                    key.clone(),
                    visibility,
                    f32::from_bits(scale as u32),
                    mask_limit,
                    key_layout,
                    value.clone(),
                    value_layout,
                    None,
                )?
            } else {
                lowering::score_softmax_value_decode(
                    builder,
                    query,
                    key.clone(),
                    visibility,
                    f32::from_bits(scale as u32),
                    mask_limit,
                    key_layout,
                    value.clone(),
                    value_layout,
                )?
            }
        } else if lengths.is_none()
            && metal_subgroup
            && batch > 1
            && mask.is_none()
            && right.is_none()
            && past == 0
            && !self.present
            && flat_key.is_none()
            && flat_value.is_none()
            && window <= 0
            && f32::from_bits(softcap as u32) == 0.
            && scalar == 0
            && queries >= 1024
            && (1024..=4096).contains(&keys)
            && depth % 4 == 0
            && depth <= 128
            && vd % 4 == 0
            && vd <= 64
            && builder.supports_x_workgroup(128)?
        {
            lowering::dense_row_attention(
                builder,
                &query,
                &key,
                &value,
                f32::from_bits(scale as u32),
            )?
        } else if flash_prefill {
            let mask_info = mask.as_ref().map(|m| {
                (
                    m.tensor.clone(),
                    m.heads,
                    geometry.mask.expect("mask geometry")[2],
                )
            });
            lowering::score_softmax_value_prefill(
                builder,
                query,
                key.clone(),
                value.clone(),
                mask_info,
                right.is_some(),
                past + lookahead,
                window,
                f32::from_bits(scale as u32),
                key_layout,
                value_layout,
            )?
        } else {
            let logits = lowering::scores_with_cache(
                builder,
                query,
                key.clone(),
                lowering::ScoreOptions {
                    query_heads: qh,
                    lengths,
                    mask,
                    right,
                    causal_offset: past,
                    scale: f32::from_bits(scale as u32),
                    softcap: f32::from_bits(softcap as u32),
                    split_scale: true,
                    window,
                    padding: None,
                    finite_causal_fill: false,
                    bfloat: false,
                    exporter_bias: false,
                    empty_external_bias: false,
                },
                key_prefix.unwrap_or_else(|| key_layout.into()),
                mask_limit.clone(),
                None,
            )?;
            let probability = if metal_subgroup
                && ((past > 0 && queries > 1 && total_keys >= 256)
                    || lowering::short_query_rows(queries, total_keys))
                && builder.supports_x_workgroup(32)?
            {
                lowering::simd_row_softmax(builder, logits)?
            } else {
                lowering::softmax_with_bound(builder, logits, None, false, bound, mask_limit)?
            };
            lowering::values_with_bound(
                builder,
                probability,
                value.clone(),
                false,
                None,
                bound,
                value_prefix.unwrap_or_else(|| value_layout.into()),
            )?
        };
        if flags & 4 != 0 && queries > 1 && qh > 1 {
            output = builder.reshape(&output, [batch, qh, queries, vd])?;
            output = builder.transpose(&output, [0, 2, 1, 3])?;
        }
        let output = builder.reshape(&output, bhwc(&geometry.outputs[0]).ok_or_else(fail)?)?;
        if self.present {
            Ok(vec![
                output,
                builder.reshape(&key, bhwc(&geometry.outputs[1]).ok_or_else(fail)?)?,
                builder.reshape(&value, bhwc(&geometry.outputs[2]).ok_or_else(fail)?)?,
            ])
        } else {
            Ok(vec![output])
        }
    }

    /// Check whether this Attention node supports direct sparse-indexed
    /// execution from `[1, expected_rows, W]` indices over `expected_keys`.
    pub(crate) fn supports_sparse_indexed(
        &self,
        shapes: &[Vec<usize>],
        expected_rows: usize,
        expected_keys: usize,
    ) -> bool {
        if self.external_cache || self.right.is_some() || self.present {
            return false;
        }
        let Some(geometry) = self.geometry_with_options(shapes, false) else {
            return false;
        };
        let [
            batch,
            _qh,
            _kh,
            queries,
            keys,
            past,
            depth,
            vd,
            _,
            _,
            softcap,
            scalar,
            _,
            window,
            ..,
        ] = geometry.geometry;
        batch == 1
            && past == 0
            && queries == expected_rows as i32
            && keys == expected_keys as i32
            && window <= 0
            && f32::from_bits(softcap as u32) == 0.0
            && scalar == 0
            && depth % 4 == 0
            && vd % 4 == 0
            && (4..=512).contains(&depth)
            && (4..=512).contains(&vd)
    }

    /// Execute whole-graph Attention directly from compact deduplicated ascending
    /// key indices `(unique_keys, counts)` produced by `visibility::emit_compact_indices`,
    /// completely bypassing the O(S * ctx) boolean visibility mask.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_graph_sparse_indexed(
        &self,
        builder: &mut crate::drift::builder::Builder,
        inputs: &[Option<crate::drift::builder::Value>],
        shapes: &[Vec<usize>],
        [flat_key, flat_value]: [Option<FlatCache>; 2],
        unique_keys: crate::drift::builder::Value,
        counts: crate::drift::builder::Value,
    ) -> Result<Vec<crate::drift::builder::Value>> {
        let fail = || {
            EpError::KernelFailed(
                "ML Drift sparse-indexed Attention requires concrete batch=1 Q/K/V without external/past cache"
                    .into(),
            )
        };
        let geometry = self.geometry_with_options(shapes, false).ok_or_else(fail)?;
        if self.external_cache || self.right.is_some() || self.present {
            return Err(fail());
        }
        let [
            batch,
            qh,
            kh,
            queries,
            keys,
            past,
            depth,
            vd,
            flags,
            scale,
            softcap,
            scalar,
            _,
            window,
            ..,
        ] = geometry.geometry;
        if batch != 1
            || past != 0
            || window > 0
            || f32::from_bits(softcap as u32) != 0.0
            || scalar != 0
            || depth % 4 != 0
            || vd % 4 != 0
            || !(4..=512).contains(&depth)
            || !(4..=512).contains(&vd)
        {
            return Err(fail());
        }
        let port = |slot: usize| inputs.get(slot).and_then(Option::as_ref).ok_or_else(fail);
        let bind =
            |builder: &mut crate::drift::builder::Builder, slot, heads, sequence, channels| {
                if flags & 4 != 0 && sequence > 1 && heads > 1 {
                    let value = builder.reshape(port(slot)?, [batch, sequence, heads, channels])?;
                    let value = builder.transpose(&value, [0, 2, 1, 3])?;
                    builder.reshape(&value, [1, batch * heads, sequence, channels])
                } else {
                    builder.reshape(port(slot)?, [1, batch * heads, sequence, channels])
                }
            };
        let query = bind(builder, 0, qh, queries, depth)?;
        let key = if flat_key.is_some() {
            port(1)?.clone()
        } else {
            bind(builder, 1, kh, keys, depth)?
        };
        let value = if flat_value.is_some() {
            port(2)?.clone()
        } else {
            bind(builder, 2, kh, keys, vd)?
        };
        let key_layout = flat_key.map(|storage| ([1, kh, keys, depth], storage));
        let value_layout = flat_value.map(|storage| ([1, kh, keys, vd], storage));
        let scale_f32 = f32::from_bits(scale as u32);
        // Use the same per-row reduction for short verification windows
        // as for standalone decode. Each split addresses one (head, row).
        let mut output = if queries <= 16 && qh.checked_mul(queries).is_some() {
            lowering::score_softmax_value_decode_sparse_indexed(
                builder,
                query,
                key,
                unique_keys,
                counts,
                scale_f32,
                key_layout,
                value,
                value_layout,
            )?
        } else {
            lowering::score_softmax_value_prefill_sparse_indexed(
                builder,
                query,
                key,
                value,
                unique_keys,
                counts,
                scale_f32,
                key_layout,
                value_layout,
            )?
        };
        if flags & 4 != 0 && queries > 1 && qh > 1 {
            output = builder.reshape(&output, [batch, qh, queries, vd])?;
            output = builder.transpose(&output, [0, 2, 1, 3])?;
        }
        let output = builder.reshape(&output, bhwc(&geometry.outputs[0]).ok_or_else(fail)?)?;
        Ok(vec![output])
    }

    fn geometry<'a>(&self, inputs: &'a [Vec<usize>]) -> Option<Attention<'a>> {
        self.geometry_with_options(inputs, true)
    }

    // Replay of an ordinary call uses the same score limits as emit_graph.
    // The packed and sparse readers can accept larger logical score shapes.
    pub(crate) fn admits_graph_outputs(
        &self,
        inputs: &[Vec<usize>],
        outputs: &[Vec<usize>],
    ) -> bool {
        self.geometry(inputs)
            .is_some_and(|plan| plan.outputs == outputs)
    }

    pub(crate) fn packed_geometry(&self, shapes: &[Vec<usize>]) -> Option<([i32; 16], Vec<usize>)> {
        let resolved = self.geometry_with_options(shapes, false)?;
        Some((resolved.geometry, resolved.outputs.into_iter().next()?))
    }

    fn geometry_with_options<'a>(
        &self,
        inputs: &'a [Vec<usize>],
        require_materialized_scores: bool,
    ) -> Option<Attention<'a>> {
        let Self {
            window,
            q_heads,
            kv_heads,
            right,
            scale,
            softcap,
            mask_present,
            has_past,
            external_cache,
            present,
        } = *self;
        let [query, key, value, ..] = inputs else {
            return None;
        };
        let sequence_first = query.len() == 3;
        let resolve = |shape: &[usize], configured: Option<usize>| -> Option<[usize; 4]> {
            checked_dims(shape)?;
            match shape {
                [batch, heads, seq, depth] if !sequence_first && configured.is_none() => {
                    Some([*batch, *heads, *seq, *depth])
                }
                [batch, seq, hidden] if sequence_first => {
                    let heads =
                        configured.filter(|&count| count > 0 && hidden.is_multiple_of(count))?;
                    Some([*batch, heads, *seq, hidden / heads])
                }
                _ => None,
            }
        };
        let [batch, qh, qseq, depth] = resolve(query, q_heads)?;
        let [kb, kvh, kseq, kd] = resolve(key, kv_heads)?;
        let [vb, vh, vseq, vd] = resolve(value, kv_heads)?;
        if kb != batch || vb != batch || vh != kvh || vseq != kseq || kd != depth || qh % kvh != 0 {
            return None;
        }

        let past = if has_past {
            let [pb, ph, seq, pd] = inputs.get(4)?.as_slice() else {
                return None;
            };
            if *pb != batch
                || *ph != kvh
                || *pd != depth
                || inputs.get(5)?.as_slice() != [batch, kvh, *seq, vd]
            {
                return None;
            }
            *seq
        } else {
            0
        };
        if external_cache && inputs.get(6)?.as_slice() != [batch] {
            return None;
        }
        // For an append the absolute query origin is past. Cross-attention
        // with unequal lengths needs a different alignment policy.
        if window > 0 && !external_cache && qseq != kseq {
            return None;
        }
        let total = kseq.checked_add(past)?;
        checked_dims(&[batch, kvh, total, depth])?;
        checked_dims(&[batch, kvh, total, vd])?;
        let score_shape = [batch, qh, qseq, total];
        if require_materialized_scores {
            checked_dims(&score_shape)?;
        } else {
            // Streaming and sparse kernels have no dense score tensor.
            // Their callers validate the actual mask storage separately.
            for &dim in &score_shape {
                if dim == 0 || dim > i32::MAX as usize {
                    return None;
                }
            }
        }
        let mask = if mask_present {
            let dims = if require_materialized_scores {
                bhwc(inputs.get(3)?)?
            } else {
                let raw = inputs.get(3)?;
                // A present scalar pads to [1; 4]. The geometry flag
                // below distinguishes it from a short one-element row.
                if raw.len() > 4 {
                    return None;
                }
                let mut padded = [1i32; 4];
                let offset = 4 - raw.len();
                for (i, &dim) in raw.iter().enumerate() {
                    if dim == 0 || dim > i32::MAX as usize {
                        return None;
                    }
                    padded[offset + i] = dim as i32;
                }
                padded
            };
            if !dims
                .iter()
                .zip(score_shape)
                .enumerate()
                .all(|(axis, (&actual, extent))| {
                    actual == 1
                        || actual as usize == extent
                        || (axis == 3 && (actual as usize) < extent)
                })
            {
                return None;
            }
            Some(dims)
        } else {
            None
        };

        let mut outputs = vec![if sequence_first {
            vec![batch, qseq, qh.checked_mul(vd)?]
        } else {
            vec![batch, qh, qseq, vd]
        }];
        checked_dims(&outputs[0])?;
        if present {
            outputs.push(vec![batch, kvh, total, depth]);
            outputs.push(vec![batch, kvh, total, vd]);
        }
        let scale = scale.unwrap_or(0.0);
        if !scale.is_finite() || scale < 0.0 || !softcap.is_finite() || softcap < 0.0 {
            return None;
        }
        let scale = if scale == 0.0 {
            1.0 / (depth as f32).sqrt()
        } else {
            scale
        };
        // The last observable key is at most K-1 positions ahead of
        // the first query for a fixed bank/append, or U-1 with live
        // lengths (even if the first query position is negative). Clip
        // in i64 before passing the distance to signed shader arithmetic.
        let span = if external_cache { qseq } else { kseq };
        let lookahead = right.map_or(0, |n| n.min(span as i64 - 1) as i32);
        let flags = i32::from(right.is_some())
            | (i32::from(present) << 1)
            | (i32::from(sequence_first) << 2)
            | (i32::from(external_cache) << 3);
        Some(Attention {
            inputs,
            outputs,
            mask,
            has_past,
            external_cache,
            geometry: [
                batch as i32,
                qh as i32,
                kvh as i32,
                qseq as i32,
                kseq as i32,
                past as i32,
                depth as i32,
                vd as i32,
                flags,
                scale.to_bits() as i32,
                softcap.to_bits() as i32,
                i32::from(mask_present && inputs[3].is_empty()),
                0,
                window,
                lookahead,
                0,
            ],
        })
    }
}
// The local shader uses the query row as its absolute position. A cache
// or separate mask needs the general path to align the two frontiers.
fn supports_prefill_window(
    window: i32,
    queries: i32,
    keys: i32,
    past: i32,
    masked: bool,
    flat: bool,
) -> bool {
    window <= 0 || (!masked && past == 0 && queries == keys && !flat)
}

#[test]
fn local_prefill_requires_an_aligned_unmasked_bank() {
    assert!(supports_prefill_window(1, 39, 39, 0, false, false));
    for (keys, past, masked, flat) in [
        (38, 0, false, false),
        (39, 1, false, false),
        (39, 0, true, false),
        (39, 0, false, true),
    ] {
        assert!(!supports_prefill_window(17, 39, keys, past, masked, flat));
        assert!(supports_prefill_window(-1, 39, keys, past, masked, flat));
    }
}

impl Attention<'_> {
    fn compile(self, backend: Arc<Backend>) -> Result<AttentionKernel> {
        let handle = lowering::compile(&backend.builder_api, self.geometry, self.mask)?;
        Ok(AttentionKernel {
            graph: DeviceGraph { handle, backend },
            inputs: self.inputs.to_vec(),
            outputs: self.outputs,
            mask: self.mask.is_some(),
            has_past: self.has_past,
            past: self.geometry[5] as usize,
            external_cache: self.external_cache,
            cache_length: self.geometry[4],
            pages: None,
        })
    }
}

struct DynamicAttention {
    spec: AttentionSpec,
    backend: Arc<Backend>,
    graph: Mutex<Option<AttentionKernel>>,
    append: Mutex<Option<append::Bucket>>,
}

impl Kernel for DynamicAttention {
    fn execute(&self, inputs: &[TensorView<'_>], outputs: &mut [TensorMut<'_>]) -> Result<()> {
        let mut graph = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift Attention specialization lock is poisoned".into())
        })?;
        if let Some(kernel) = graph.as_ref().filter(|kernel| {
            kernel
                .inputs
                .iter()
                .map(Vec::as_slice)
                .eq(inputs.iter().map(|input| input.shape))
        }) {
            return kernel.execute(inputs, outputs);
        }
        let shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        let geometry = self.spec.geometry(&shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift Attention cannot bind {shapes:?}; check batch, head, sequence and mask dimensions"
            ))
        })?;
        if let Some(capacity) = append::capacity(&geometry) {
            drop(graph);
            let mut slot = self.append.lock().map_err(|_| {
                EpError::KernelFailed("ML Drift Attention append lock is poisoned".into())
            })?;
            return append::Bucket::run(&mut slot, self, &geometry, capacity, inputs, outputs);
        }
        let new_past = geometry.geometry[5] as usize;
        if let Some(prev) = graph.as_ref()
            && self.spec.has_past
            && prev.past != new_past
            && !crate::allow_dynamic_kv()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Attention refused to recompile a growing dynamic KV cache (past sequence changed from {} to {}). \
                 Export fixed-capacity in-place KV (ScatterElements along axis 2 with a LessOrEqual position mask) so the graph compiles once and updates KV in place; \
                 set NXRT_DRIFT_ALLOW_DYNAMIC_KV=1 only to debug legacy dynamic KV models.",
                prev.past, new_past
            )));
        }
        graph
            .insert(geometry.compile(Arc::clone(&self.backend))?)
            .execute(inputs, outputs)
    }
}

struct AttentionKernel {
    graph: DeviceGraph,
    inputs: Vec<Vec<usize>>,
    outputs: Vec<Vec<usize>>,
    mask: bool,
    has_past: bool,
    past: usize,
    external_cache: bool,
    cache_length: i32,
    pages: Option<indexed::Pages>,
}

impl Kernel for AttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
            "ML Drift Attention requires dense host FP32 activations, caches and outputs, and an optional boolean or FP32 mask".into()
        )
        };
        let input = |index: usize| {
            let view = inputs.get(index)?;
            (view.shape == self.inputs.get(index)?.as_slice()
                && view.is_contiguous()
                && view.device.is_host_accessible()
                && !view.is_absent())
            .then_some(view)
        };
        let mut sources = Vec::with_capacity(self.inputs.len());
        let bind_float = |index| {
            let view = input(index)
                .filter(|view| view.dtype == DataType::Float32)
                .ok_or_else(invalid)?;
            let pointer = view.data_ptr::<f32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            Ok(pointer.cast::<c_void>())
        };
        for index in 0..3 {
            sources.push(bind_float(index)?);
        }
        let mask_bias;
        let visibility;
        if self.mask {
            let mask = input(3).ok_or_else(invalid)?;
            if self
                .pages
                .is_some_and(|p| p.mask_storage.dtype() != mask.dtype)
            {
                return Err(invalid());
            }
            match mask.dtype {
                DataType::Float32 => sources.push(bind_float(3)?),
                DataType::Bool => {
                    let pointer = mask.data_ptr::<u8>();
                    if pointer.is_null() {
                        return Err(invalid());
                    }
                    // SAFETY: each element of the validated dense boolean view is one byte.
                    let values =
                        unsafe { std::slice::from_raw_parts(pointer, mask.shape.iter().product()) };
                    if self.pages.is_some() {
                        // Skip masked keys before the dot product, even when
                        // invisible rows contain non-finite data.
                        let keys = mask.shape.last().copied().unwrap_or(1);
                        visibility = indexed::pack_visibility(values, keys);
                        sources.push(visibility.as_ptr().cast());
                    } else {
                        mask_bias = values
                            .iter()
                            .map(|&value| if value == 0 { f32::NEG_INFINITY } else { 0.0 })
                            .collect::<Vec<_>>();
                        sources.push(mask_bias.as_ptr().cast());
                    }
                }
                _ => return Err(invalid()),
            }
        }
        if self.pages.is_some_and(|p| p.bounds.is_some()) {
            let bounds = input(sources.len()).filter(|v| v.dtype == DataType::Int32).ok_or_else(|| EpError::KernelFailed(
                "Drift indexed Attention needs dense INT32 row bounds matching the compiled batch, head and query axes".into()))?;
            let pointer = bounds.data_ptr::<i32>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            sources.push(pointer.cast());
        }
        if self.has_past {
            for index in 4..6 {
                if self.past > 0 {
                    sources.push(bind_float(index)?);
                } else {
                    input(index)
                        .filter(|view| view.dtype == DataType::Float32)
                        .ok_or_else(invalid)?;
                }
            }
        }
        let lengths;
        if self.external_cache {
            // Indexed graphs omit empty ONNX slots. The table follows
            // lengths in the backend graph built by compile_with_pages.
            let port = if self.pages.is_some() {
                sources.len()
            } else {
                6
            };
            let view = input(port)
                .filter(|view| view.dtype == DataType::Int64)
                .ok_or_else(invalid)?;
            let pointer = view.data_ptr::<i64>();
            if pointer.is_null() || !pointer.is_aligned() {
                return Err(invalid());
            }
            // SAFETY: the validated dense INT64 vector has one entry per batch.
            let raw = unsafe { std::slice::from_raw_parts(pointer, view.shape[0]) };
            lengths = raw.iter().enumerate().map(|(index, &length)| {
                if (0..=i64::from(self.cache_length)).contains(&length) {
                    Ok(length as i32)
                } else {
                    Err(EpError::KernelFailed(format!(
                        "ML Drift Attention nonpad_kv_seqlen[{index}]={length} must be in 0..={}",
                        self.cache_length,
                    )))
                }
            }).collect::<Result<Vec<_>>>()?;
            sources.push(lengths.as_ptr().cast());
        }
        let normalized;
        if let Some(pages) = self.pages {
            let table = input(sources.len())
                .filter(|view| view.dtype == DataType::Int32)
                .ok_or_else(invalid)?;
            // Gather must reject invalid indices even for fully masked blocks.
            normalized = pages.indices(table)?;
            sources.push(normalized.as_ptr().cast());
        }
        if outputs.len() != self.outputs.len() {
            return Err(invalid());
        }
        let mut destinations = Vec::with_capacity(outputs.len());
        for (output, expected) in outputs.iter_mut().zip(&self.outputs) {
            let pointer = output.data_ptr_mut::<f32>();
            if output.shape != expected
                || output.dtype != DataType::Float32
                || !output.is_contiguous()
                || !output.device.is_host_accessible()
                || output.is_absent()
                || pointer.is_null()
                || !pointer.is_aligned()
            {
                return Err(invalid());
            }
            destinations.push(pointer.cast());
        }
        let mut error = [0; 1024];
        // SAFETY: dense input and output buffers match the compiled ports and remain live.
        let status = unsafe { self.graph.handle.run(&sources, &destinations, &mut error) };
        if status != 0 {
            return Err(diagnostic("execute Attention", &error));
        }
        Ok(())
    }
}

/// One F32 score per key plus a shared i32 for the final value pass.
/// Older backends did not report the limit and keep the existing bound.
pub(crate) fn bounded_decode_keys(workgroup_bytes: u32) -> usize {
    const KEY_BYTES: u32 = size_of::<f32>() as u32;
    const USED_BLOCK_BYTES: u32 = size_of::<i32>() as u32;
    if workgroup_bytes == 0 {
        return 1024;
    }
    (workgroup_bytes.saturating_sub(USED_BLOCK_BYTES) / KEY_BYTES).min(4096) as usize
}

#[test]
fn bounded_decode_respects_reported_workgroup_storage() {
    assert_eq!(bounded_decode_keys(0), 1024);
    assert_eq!(bounded_decode_keys(8 * 1024), 2047);
    assert_eq!(bounded_decode_keys(16 * 1024 + 4), 4096);
    assert_eq!(bounded_decode_keys(32 * 1024), 4096);
}

/// Return the upper bound of visible score blocks for one boolean mask row.
pub(crate) fn mask_bound(
    builder: &mut crate::drift::builder::Builder,
    mask: &crate::drift::builder::Value,
    parallel: bool,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let serial = r#"
MAIN_FUNCTION($0) {
  int end = args.mask.Slices();
  while (end > 0) {
    int4 block = args.mask.Read(0, 0, end - 1);
    if (block.x != 0 || block.y != 0 || block.z != 0 || block.w != 0) break;
    --end;
  }
  args.limit.Write(ucl::Init<int4>(end), 0, 0, 0);
}
"#;
    let parallel_shader = r#"
MAIN_FUNCTION($0) {
  int lane = ucl::GetLocalId<0>();
  int last = 0;
  for (int slice = args.mask.Slices() - 1 - lane; slice >= 0; slice -= 32) {
    int4 block = args.mask.Read(0, 0, slice);
    if (block.x != 0 || block.y != 0 || block.z != 0 || block.w != 0) {
      last = slice + 1;
      break;
    }
  }
  int end = simd_max(last);
  if (lane == 0) args.limit.Write(ucl::Init<int4>(end), 0, 0, 0);
}
"#;
    let (shader, group) = if parallel {
        (parallel_shader, [32, 1, 1])
    } else {
        (serial, [1; 3])
    };
    let mut values = unsafe {
        // SAFETY: the group scans only the declared slices. Lane zero writes
        // the only output. The caller checks Metal subgroup support.
        builder.shader(
            shader,
            &[(c"mask", mask)],
            &[(c"limit", Tensor::new([1; 4], Scalar::I32)?)],
            Some(group),
            Some(group),
        )
    }?;
    Ok(values.remove(0))
}

#[test]
fn full_prefix_lengths_shift_only_the_causal_diagonal() {
    use nxrt_ir::{Attribute, NodeId, ValueId};
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![
            Some(ValueId(0)),
            Some(ValueId(1)),
            Some(ValueId(2)),
            None,
            None,
            None,
            Some(ValueId(3)),
        ],
        vec![ValueId(4)],
    );
    node.attributes
        .insert("is_causal".into(), Attribute::Int(1));
    let mut spec = AttentionSpec::parse(&node, 29).unwrap();
    let mut shapes = vec![
        vec![2, 2, 4, 8],
        vec![2, 2, 7, 8],
        vec![2, 2, 7, 8],
        vec![],
        vec![],
        vec![],
        vec![2],
    ];
    assert!(!spec.fold_full_lengths(&shapes, 6));
    shapes[6] = vec![1];
    assert!(!spec.fold_full_lengths(&shapes, 7));
    shapes[6] = vec![2];
    assert!(spec.fold_full_lengths(&shapes, 7));
    let plan = spec.geometry(&shapes).unwrap();
    assert!(!plan.external_cache);
    assert_eq!(plan.geometry[14], 3);
}

#[test]
fn standard_precision_requires_float_softmax() {
    use nxrt_ir::{Attribute, NodeId, ValueId};
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(ValueId(0)); 3],
        vec![ValueId(1)],
    );
    for precision in [0, 1, 10, 11, 16] {
        node.attributes
            .insert("softmax_precision".into(), Attribute::Int(precision));
        assert_eq!(AttentionSpec::parse(&node, 29).is_some(), precision == 1);
    }
}

#[test]
fn standard_window_uses_inclusive_shader_width() {
    use nxrt_ir::{Attribute, NodeId, ValueId};
    let mut n = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(ValueId(0)); 3],
        vec![ValueId(1)],
    );
    for (right, expected) in [
        (-2, None),
        (-1, Some(None)),
        (0, Some(Some(0))),
        (1, Some(Some(1))),
        (i64::MAX, Some(Some(i64::MAX))),
    ] {
        n.attributes
            .insert("right_window_size".into(), Attribute::Int(right));
        assert!(AttentionSpec::parse(&n, 24).is_none());
        for opset in [25, 29] {
            assert_eq!(AttentionSpec::parse(&n, opset).map(|s| s.right), expected);
        }
    }
    let mut spec = AttentionSpec::parse(&n, 29).unwrap();
    let mut inputs = vec![vec![1, 1, 7, 4], vec![1, 1, 11, 4], vec![1, 1, 11, 4]];
    assert_eq!(spec.geometry(&inputs).unwrap().geometry[14], 10);
    spec.external_cache = true;
    inputs.extend([vec![], vec![], vec![], vec![1]]);
    assert_eq!(spec.geometry(&inputs).unwrap().geometry[14], 6);
    // The first query may precede the first live key. Clipping to K-1
    // here would incorrectly hide visible keys.
    inputs[1][2] = 2;
    inputs[2][2] = 2;
    spec.right = Some(3);
    assert_eq!(spec.geometry(&inputs).unwrap().geometry[14], 3);

    // A positive right extent cannot override an explicit causal bound.
    n.attributes.insert("is_causal".into(), Attribute::Int(1));
    assert_eq!(AttentionSpec::parse(&n, 29).unwrap().right, Some(0));
    n.attributes.remove("right_window_size");
    for (left, width) in [
        (-2, None),
        (-1, Some(-1)),
        (0, Some(1)),
        (5, Some(6)),
        (i64::MAX, None),
    ] {
        n.attributes
            .insert("left_window_size".into(), Attribute::Int(left));
        assert!(AttentionSpec::parse(&n, 24).is_none());
        for opset in [25, 29] {
            assert_eq!(AttentionSpec::parse(&n, opset).map(|s| s.window), width);
        }
    }
}

#[test]
#[ignore = "requires a built Drift Metal backend and a Metal device"]
fn metal_append_lookahead() -> Result<()> {
    use nxrt_ep_api::{DevicePtr, DevicePtrMut};
    use nxrt_ir::{Attribute, DeviceId, NodeId, ValueId, compute_contiguous_strides};

    let path = std::path::PathBuf::from(std::env::var_os(crate::BACKEND_PATH).unwrap());
    let backend = Arc::new(Backend::load(&path)?);
    assert!(backend.builder_api.supports_subgroup());
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        (0..6).map(|i| (i != 3).then_some(ValueId(i))).collect(),
        vec![ValueId(6)],
    );
    node.attributes
        .insert("right_window_size".into(), Attribute::Int(2));
    let spec = AttentionSpec::parse(&node, 29).unwrap();
    let queries = 64;
    let past = 3;
    // Short scores and unmasked flash. Equal logits give the mean of the
    // absolute key positions through past + query + 2, clipped at the end.
    for keys in [11, 32768] {
        let shapes = [queries, keys, keys, 0, past, past].map(|n| vec![1, 1, n, 4]);
        let kernel = spec.geometry(&shapes).unwrap().compile(backend.clone())?;
        let strides = shapes
            .each_ref()
            .map(|s| compute_contiguous_strides(s).unwrap());
        let values = |start, n| {
            (start..start + n)
                .flat_map(|i| [i as f32; 4])
                .collect::<Vec<_>>()
        };
        let data = [
            vec![0f32; queries * 4],
            vec![0.; keys * 4],
            values(past, keys),
            vec![],
            vec![0.; past * 4],
            values(0, past),
        ];
        let inputs = std::array::from_fn::<_, 6, _>(|i| {
            TensorView::new(
                DevicePtr(data[i].as_ptr().cast()),
                DataType::Float32,
                &shapes[i],
                &strides[i],
                DeviceId::cpu(),
            )
        });
        let mut out = vec![f32::NAN; queries * 4];
        let output = TensorMut::new(
            DevicePtrMut(out.as_mut_ptr().cast()),
            DataType::Float32,
            &shapes[0],
            &strides[0],
            DeviceId::cpu(),
        );
        kernel.execute(&inputs, &mut [output])?;
        for (i, row) in out.chunks_exact(4).enumerate() {
            let expected = (past + (i + 2).min(keys - 1)) as f32 * 0.5;
            assert!(
                row.iter().all(|v| (v - expected).abs() < 1e-4),
                "keys={keys}, row {i}: {row:?} vs {expected}"
            );
        }
    }
    Ok(())
}
