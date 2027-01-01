//! Portable host implementation and claim contract for
//! `pkg.nxrt._private::CompressedSparseAttention` v1.
//!
//! The registered operator exposes the complete frozen stateful v1 boundary.
//! Ratio-128 and ratio-4 own their persistent compressed records and incremental
//! carries. Ratio-4 additionally builds the shared FP4 index-key stream and
//! learned top-k selection. Equal scores use the same lower-index-first rule as
//! ONNX TopK; the MTP sidecar remains an explicit Unsupported path.

use std::borrow::Cow;

use nxrt_ep_api::kernel::check_arity;
use nxrt_ep_api::tensor::host::{to_dense_bytes, to_dense_i64, write_dense_bytes, write_dense_f32};
use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Dim, Node, Shape, as_static_shape};

use super::block_dequant::{
    FP4_E2M1_BLOCK_SIZE, FP4_E2M1_PACKED_BYTES, FP8_E4M3_BLOCK_SIZE, FP8_E4M3_PACKED_BYTES,
    dequantize_fp4_e2m1_block, dequantize_fp8_e4m3_block, quantize_fp4_e2m1_block,
    quantize_fp8_e4m3_block,
};
use super::sparse_kv_gather::{
    checked_layout, checked_product, fallible_filled, read_dense_f32, read_dense_indices,
    sparse_kv_gather_masked_f32,
};

pub const OP: &str = "CompressedSparseAttention";
const LAYOUT_VERSION: i64 = 1;
const FROZEN_V1_REQUIRED_INPUTS: usize = 11;
const FROZEN_V1_MAX_INPUTS: usize = 20;
const FROZEN_V1_REQUIRED_OUTPUTS: usize = 3;
const FROZEN_V1_MAX_OUTPUTS: usize = 6;
const FROZEN_V1_REQUIRED_INPUT_NAMES: [&str; FROZEN_V1_REQUIRED_INPUTS] = [
    "query",
    "current_kv",
    "compressor_kv",
    "compressor_gate",
    "compressor_ape",
    "compressor_norm",
    "past_compressed_kv",
    "past_compression_carry",
    "seqlens_k",
    "total_sequence_length",
    "head_sink",
];

pub struct CompressedSparseAttentionFactory;

struct StatefulCompressedSparseAttentionKernel {
    num_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    compression_ratio: usize,
    index_num_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    scale: f32,
    cache_format: CacheFormat,
}

struct CompressedSparseAttentionKernel {
    num_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    compression_ratio: usize,
    index_num_heads: usize,
    scale: f32,
    cache_format: CacheFormat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheFormat {
    F32,
    // Uint8 records concatenate `[E8M0 scale, 64 E4M3FN values]` blocks for
    // non-RoPE dimensions, followed by little-endian BF16 RoPE values.
    Fp8E4m3Block64,
    // Uint8 records concatenate `[E8M0 scale, 16 adjacent-nibble bytes]` blocks.
    Fp4E2m1Block32,
}

impl CacheFormat {
    fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Fp8E4m3Block64 => "fp8_e4m3_block64",
            Self::Fp4E2m1Block32 => "fp4_e2m1_block32",
        }
    }

    fn parse(value: &str) -> Result<Self> {
        match value {
            "f32" => Ok(Self::F32),
            "fp8_e4m3_block64" => Ok(Self::Fp8E4m3Block64),
            "fp4_e2m1_block32" => Ok(Self::Fp4E2m1Block32),
            _ => Err(unsupported(format!(
                "cache_format='{value}' is unsupported; expected f32, fp8_e4m3_block64, or fp4_e2m1_block32"
            ))),
        }
    }

    fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => None,
            Self::Fp8E4m3Block64 => Some((FP8_E4M3_BLOCK_SIZE, FP8_E4M3_PACKED_BYTES + 1)),
            Self::Fp4E2m1Block32 => Some((FP4_E2M1_BLOCK_SIZE, FP4_E2M1_PACKED_BYTES + 1)),
        }
    }

    fn stored_width(self, logical_width: usize, qk_rope_head_dim: usize) -> Result<usize> {
        match self {
            Self::F32 => Ok(logical_width),
            Self::Fp8E4m3Block64 => {
                let non_rope = logical_width.checked_sub(qk_rope_head_dim).ok_or_else(|| {
                    error(format!(
                        "qk_rope_head_dim {qk_rope_head_dim} exceeds head_dim {logical_width}"
                    ))
                })?;
                if !non_rope.is_multiple_of(FP8_E4M3_BLOCK_SIZE) {
                    return Err(error(format!(
                        "non-RoPE head dimension {non_rope} must be divisible by FP8 block size {FP8_E4M3_BLOCK_SIZE}"
                    )));
                }
                let fp8_bytes = non_rope
                    .checked_div(FP8_E4M3_BLOCK_SIZE)
                    .and_then(|blocks| blocks.checked_mul(FP8_E4M3_PACKED_BYTES + 1))
                    .ok_or_else(|| error("FP8 cache record width overflow"))?;
                let rope_bytes = qk_rope_head_dim
                    .checked_mul(std::mem::size_of::<u16>())
                    .ok_or_else(|| error("BF16 RoPE tail width overflow"))?;
                fp8_bytes
                    .checked_add(rope_bytes)
                    .filter(|&bytes| bytes <= isize::MAX as usize)
                    .ok_or_else(|| {
                        error("hybrid cache record width overflow or exceeds isize::MAX")
                    })
            }
            Self::Fp4E2m1Block32 => {
                if !logical_width.is_multiple_of(FP4_E2M1_BLOCK_SIZE) {
                    return Err(error(format!(
                        "head_dim {logical_width} must be divisible by FP4 block size {FP4_E2M1_BLOCK_SIZE}"
                    )));
                }
                logical_width
                    .checked_div(FP4_E2M1_BLOCK_SIZE)
                    .and_then(|blocks| blocks.checked_mul(FP4_E2M1_PACKED_BYTES + 1))
                    .filter(|&bytes| bytes <= isize::MAX as usize)
                    .ok_or_else(|| error("FP4 cache record width overflow or exceeds isize::MAX"))
            }
        }
    }

    fn dtype(self) -> DataType {
        match self {
            Self::F32 => DataType::Float32,
            Self::Fp8E4m3Block64 | Self::Fp4E2m1Block32 => DataType::Uint8,
        }
    }
}

impl KernelFactory for CompressedSparseAttentionFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        shapes: &[nxrt_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        unsupported_reason(node, shapes, input_dtypes).map(|reason| reason.into_owned())
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        self.create_impl(node, input_shapes, false)
    }
}

impl CompressedSparseAttentionFactory {
    fn create_impl(
        &self,
        node: &Node,
        input_shapes: &[Vec<usize>],
        assembled_cache_reference: bool,
    ) -> Result<Box<dyn Kernel>> {
        #[cfg(test)]
        CSA_FACTORY_CREATES.with(|count| count.set(count.get() + 1));
        let attributes = CsaAttributes::parse_impl(node, assembled_cache_reference)?;
        if !assembled_cache_reference {
            return Ok(attributes.into_host_kernel());
        }
        let CsaAttributes {
            num_heads,
            head_dim,
            qk_rope_head_dim,
            compression_ratio,
            index_num_heads,
            scale,
            cache_format,
            ..
        } = attributes;

        if input_shapes.len() >= 4 {
            infer_output_shape_for_format(
                [
                    &input_shapes[0],
                    &input_shapes[1],
                    &input_shapes[2],
                    &input_shapes[3],
                ],
                num_heads,
                head_dim,
                qk_rope_head_dim,
                cache_format,
            )?;
        }
        Ok(Box::new(CompressedSparseAttentionKernel {
            num_heads,
            head_dim,
            qk_rope_head_dim,
            compression_ratio,
            index_num_heads,
            scale,
            cache_format,
        }))
    }

    #[cfg(test)]
    fn create_assembled_cache_reference(
        &self,
        node: &Node,
        input_shapes: &[Vec<usize>],
    ) -> Result<Box<dyn Kernel>> {
        self.create_impl(node, input_shapes, true)
    }
}

/// Parsed metadata carries no execution buffers, cache ownership or grants.
pub struct CsaAttributes {
    input_count: usize,
    has_attention_bias: bool,
    num_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    compression_ratio: usize,
    index_num_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    scale: f32,
    cache_format: CacheFormat,
}

#[cfg(test)]
thread_local! {
    static CSA_FACTORY_CREATES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl CsaAttributes {
    /// Validate the complete frozen stateful v1 schema and its attributes.
    pub fn parse(node: &Node) -> Result<Self> {
        Self::parse_impl(node, false)
    }

    fn parse_impl(node: &Node, assembled_cache_reference: bool) -> Result<Self> {
        if !assembled_cache_reference {
            validate_frozen_v1_schema(node)?;
        }
        let num_heads = required_positive_int(node, "num_heads")?;
        let head_dim = required_positive_int(node, "head_dim")?;
        let qk_rope_head_dim = optional_nonnegative_int(node, "qk_rope_head_dim", 0)?;
        if qk_rope_head_dim > head_dim {
            return Err(error(format!(
                "qk_rope_head_dim {qk_rope_head_dim} exceeds head_dim {head_dim}"
            )));
        }
        let compression_ratio = required_positive_int(node, "compression_ratio")?;
        if !matches!(compression_ratio, 4 | 128) {
            return Err(error(format!(
                "compression_ratio must be exactly 4 or 128, got {compression_ratio}"
            )));
        }
        if !assembled_cache_reference {
            validate_ratio_specific_v1_schema(node, compression_ratio)?;
        }
        let index_num_heads = optional_nonnegative_int(node, "index_num_heads", 0)?;
        let index_head_dim = optional_nonnegative_int(node, "index_head_dim", 0)?;
        let index_topk = optional_nonnegative_int(node, "index_topk", 0)?;
        if compression_ratio == 4
            && (index_num_heads == 0 || index_head_dim == 0 || index_topk == 0)
        {
            return Err(error(
                "ratio-4 requires positive index_num_heads, index_head_dim, and index_topk",
            ));
        }
        if compression_ratio == 128
            && (index_num_heads != 0 || index_head_dim != 0 || index_topk != 0)
        {
            return Err(error(
                "ratio-128 requires index_num_heads=index_head_dim=index_topk=0",
            ));
        }
        require_int_attr(node, "causal", 1)?;
        require_int_attr(node, "cache_layout_version", LAYOUT_VERSION)?;
        require_int_attr(node, "index_layout_version", LAYOUT_VERSION)?;
        let sink_mode = node
            .attr("sink_mode")
            .map(|attribute| {
                attribute
                    .as_str()
                    .ok_or_else(|| error("attribute sink_mode must be a UTF-8 string"))
            })
            .transpose()?
            .unwrap_or("logit_only");
        if sink_mode != "logit_only" {
            return Err(unsupported(format!(
                "sink_mode='{sink_mode}' is unsupported for the learned per-head logit input \
                 `head_sink`; v1 requires 'logit_only'. Metadata `sink_tokens` configures retained \
                 prefix tokens and is unrelated"
            )));
        }
        let cache_format = node
            .attr("cache_format")
            .map(|attribute| {
                attribute
                    .as_str()
                    .ok_or_else(|| error("attribute cache_format must be a UTF-8 string"))
            })
            .transpose()?
            .unwrap_or("f32");
        let cache_format = CacheFormat::parse(cache_format)?;
        let scale = node
            .attr("scale")
            .and_then(|attribute| attribute.as_float())
            .unwrap_or(0.0);
        if !scale.is_finite() || scale < 0.0 {
            return Err(error("scale must be finite and non-negative"));
        }

        Ok(Self {
            input_count: node.inputs().len(),
            has_attention_bias: node.inputs().get(19).is_some_and(Option::is_some),
            num_heads,
            head_dim,
            qk_rope_head_dim,
            compression_ratio,
            index_num_heads,
            index_head_dim,
            index_topk,
            scale,
            cache_format,
        })
    }

    pub fn compression_ratio(&self) -> usize {
        self.compression_ratio
    }

    pub fn cache_format(&self) -> CacheFormat {
        self.cache_format
    }

    pub fn qk_rope_head_dim(&self) -> usize {
        self.qk_rope_head_dim
    }

    pub fn index_num_heads(&self) -> usize {
        self.index_num_heads
    }

    pub fn index_head_dim(&self) -> usize {
        self.index_head_dim
    }

    /// A zero scale defers to the kernel's default for the attention geometry.
    pub fn configured_scale(&self) -> f32 {
        self.scale
    }

    /// Build the same stateful host kernel used by CPU execution and CUDA staging.
    pub fn into_host_kernel(self) -> Box<dyn Kernel> {
        Box::new(StatefulCompressedSparseAttentionKernel {
            num_heads: self.num_heads,
            head_dim: self.head_dim,
            qk_rope_head_dim: self.qk_rope_head_dim,
            compression_ratio: self.compression_ratio,
            index_num_heads: self.index_num_heads,
            index_head_dim: self.index_head_dim,
            index_topk: self.index_topk,
            scale: self.scale,
            cache_format: self.cache_format,
        })
    }

    /// Validate positional coverage, then backend constraints and the frozen input contract.
    pub fn validate_claim_inputs(
        &self,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        bias_dtype: ClaimBiasDtype,
        check_backend_metadata: impl FnOnce() -> std::result::Result<(), String>,
    ) -> std::result::Result<(), String> {
        if shapes.len() != self.input_count || input_dtypes.len() != self.input_count {
            return Err(format!(
                "claim metadata must cover all {} positional inputs (got {} shapes and {} dtypes)",
                self.input_count,
                shapes.len(),
                input_dtypes.len()
            ));
        }
        check_backend_metadata()?;
        match self.compression_ratio {
            4 => validate_ratio4_claim(self, shapes, input_dtypes)?,
            128 => validate_ratio128_claim(self, shapes, input_dtypes)?,
            _ => unreachable!("the frozen CSA schema accepts only ratios 4 and 128"),
        }
        validate_attention_bias_claim(self, shapes, input_dtypes, bias_dtype)
    }
}

mod admission;
pub use admission::*;

use ClaimShapeAxis::{Any, Fixed, NonZero, Same};

mod stateful;

mod ratio4;
use ratio4::*;

mod compressed;
use compressed::*;

mod attention;
use attention::*;

fn validate_frozen_v1_schema(node: &Node) -> Result<()> {
    if !(FROZEN_V1_REQUIRED_INPUTS..=FROZEN_V1_MAX_INPUTS).contains(&node.inputs().len()) {
        return Err(error(format!(
            "frozen v1 requires {FROZEN_V1_REQUIRED_INPUTS}..={FROZEN_V1_MAX_INPUTS} positional inputs, got {}",
            node.inputs().len()
        )));
    }
    if !(FROZEN_V1_REQUIRED_OUTPUTS..=FROZEN_V1_MAX_OUTPUTS).contains(&node.outputs().len()) {
        return Err(error(format!(
            "frozen v1 requires {FROZEN_V1_REQUIRED_OUTPUTS}..={FROZEN_V1_MAX_OUTPUTS} outputs, got {}",
            node.outputs().len()
        )));
    }
    for (index, name) in FROZEN_V1_REQUIRED_INPUT_NAMES.iter().enumerate() {
        if node.inputs()[index].is_none() {
            return Err(error(format!(
                "required frozen-v1 input {index} ('{name}') is omitted"
            )));
        }
    }
    Ok(())
}

fn validate_ratio_specific_v1_schema(node: &Node, compression_ratio: usize) -> Result<()> {
    match compression_ratio {
        4 => {
            if node.inputs().len() < 19 || node.inputs()[11..19].iter().any(Option::is_none) {
                return Err(error(
                    "ratio-4 requires all eight positional index inputs (11..=18)",
                ));
            }
            if !(5..=6).contains(&node.outputs().len()) {
                return Err(error(format!(
                    "ratio-4 requires 5 or 6 outputs, got {}",
                    node.outputs().len()
                )));
            }
        }
        128 => {
            if node.inputs().iter().skip(11).take(8).any(Option::is_some) {
                return Err(unsupported(
                    "ratio-4-only inputs (11..=18) are not supported by the ratio-128 stateful path",
                ));
            }
            if node.outputs().len() != FROZEN_V1_REQUIRED_OUTPUTS {
                return Err(unsupported(format!(
                    "ratio-128 supports exactly {FROZEN_V1_REQUIRED_OUTPUTS} outputs, got {}",
                    node.outputs().len()
                )));
            }
        }
        _ => unreachable!("compression ratio was validated before schema validation"),
    }
    Ok(())
}

fn validate_frozen_v1_runtime_arity(inputs: &[TensorView], outputs: &[TensorMut]) -> Result<()> {
    if !(FROZEN_V1_REQUIRED_INPUTS..=FROZEN_V1_MAX_INPUTS).contains(&inputs.len()) {
        return Err(error(format!(
            "frozen v1 requires {FROZEN_V1_REQUIRED_INPUTS}..={FROZEN_V1_MAX_INPUTS} positional inputs, got {}",
            inputs.len()
        )));
    }
    if !(FROZEN_V1_REQUIRED_OUTPUTS..=FROZEN_V1_MAX_OUTPUTS).contains(&outputs.len()) {
        return Err(error(format!(
            "frozen v1 requires {FROZEN_V1_REQUIRED_OUTPUTS}..={FROZEN_V1_MAX_OUTPUTS} outputs, got {}",
            outputs.len()
        )));
    }
    Ok(())
}

impl Kernel for CompressedSparseAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(OP, inputs, outputs, 4, 6, 1)?;
        for (name, input) in [("query", &inputs[0]), ("head_sink", &inputs[3])] {
            require_dtype(name, input.dtype, DataType::Float32)?;
        }
        require_dtype("cache", inputs[1].dtype, self.cache_format.dtype())?;
        if !matches!(inputs[2].dtype, DataType::Int32 | DataType::Int64) {
            return Err(error(format!(
                "indices must have dtype Int32 or Int64, got {:?}",
                inputs[2].dtype
            )));
        }
        require_dtype("Y", outputs[0].dtype, DataType::Float32)?;

        let expected_output = infer_output_shape_for_format(
            [
                inputs[0].shape,
                inputs[1].shape,
                inputs[2].shape,
                inputs[3].shape,
            ],
            self.num_heads,
            self.head_dim,
            self.qk_rope_head_dim,
            self.cache_format,
        )?;
        if outputs[0].shape != expected_output {
            return Err(error(format!(
                "Y must have shape {expected_output:?}, got {:?}",
                outputs[0].shape
            )));
        }
        let query_shape = shape4("query", inputs[0].shape)?;
        let cache_shape = shape4("cache", inputs[1].shape)?;
        let indices_shape = shape4("indices", inputs[2].shape)?;
        let [batch, sequence, heads, dim] = query_shape;
        let groups = cache_shape[1];
        if groups != 1 && groups != heads {
            return Err(unsupported(format!(
                "cache/index groups must be 1 or num_heads ({heads}) in the Phase-1 skeleton, got {groups}"
            )));
        }
        if self.compression_ratio == 4 && groups != 1 && groups != self.index_num_heads {
            return Err(error(format!(
                "ratio-4 grouped indices must use 1 or index_num_heads={} groups, got {groups}",
                self.index_num_heads
            )));
        }
        debug_assert_eq!(dim, self.head_dim);
        debug_assert_eq!(heads, self.num_heads);
        let valid_lengths = inputs
            .get(4)
            .filter(|input| !input.is_absent())
            .map(|input| read_valid_lengths(input, batch, cache_shape[2]))
            .transpose()?;
        let attention_bias = inputs
            .get(5)
            .filter(|input| !input.is_absent())
            .map(|input| AttentionBias::new(input, [batch, heads, sequence, indices_shape[3]]))
            .transpose()?;

        let query = read_dense_f32(&inputs[0], "query")?;
        let cache = dequantize_cache(
            &inputs[1],
            cache_shape,
            dim,
            self.qk_rope_head_dim,
            self.cache_format,
        )?;
        let indices = read_dense_indices(&inputs[2], "indices")?;
        let sink = read_dense_f32(&inputs[3], "head_sink")?;
        let gathered = sparse_kv_gather_masked_f32(
            &cache,
            [batch, groups, cache_shape[2], dim],
            &indices,
            indices_shape,
            valid_lengths.as_deref(),
        )?;

        let selections = indices_shape[3];
        let output_elements = checked_layout(
            &[batch, sequence, heads, dim],
            std::mem::size_of::<f32>(),
            "Y",
        )?;
        let score_elements =
            checked_product(&[batch, heads, sequence, selections], "score element count")?;
        checked_layout(
            &[batch, heads, sequence, selections],
            std::mem::size_of::<f32>(),
            "scores",
        )?;
        let mut scores = fallible_filled(score_elements, f32::NEG_INFINITY, "attention scores")?;
        let mut output = fallible_filled(output_elements, 0.0f32, "attention output")?;
        let scale = if self.scale == 0.0 {
            1.0 / (dim as f32).sqrt()
        } else {
            self.scale
        };

        for b in 0..batch {
            for (h, sink_value) in sink.iter().copied().enumerate().take(heads) {
                let group = if groups == 1 { 0 } else { h };
                for s in 0..sequence {
                    let score_row = flat4(
                        [b, h, s, 0],
                        [batch, heads, sequence, selections],
                        "score row",
                    )?;
                    let gathered_row = flat4(
                        [b, group, s, 0],
                        [batch, groups, sequence, selections],
                        "gathered row",
                    )?;
                    let query_row =
                        flat4([b, s, h, 0], [batch, sequence, heads, dim], "query row")?;
                    let mut maximum = f32::NEG_INFINITY;
                    for k in 0..selections {
                        let record = gathered_row
                            .checked_add(k)
                            .ok_or_else(|| error("gathered validity offset overflow"))?;
                        if !gathered.valid[record] {
                            continue;
                        }
                        let kv_row = record
                            .checked_mul(dim)
                            .ok_or_else(|| error("gathered KV offset overflow"))?;
                        let mut score = 0.0f32;
                        for d in 0..dim {
                            score += query[query_row + d] * gathered.values[kv_row + d];
                        }
                        score *= scale;
                        if let Some(bias) = &attention_bias {
                            score += bias.at(b, h, s, k)?;
                        }
                        scores[score_row + k] = score;
                        maximum = maximum.max(score);
                    }
                    if maximum == f32::NEG_INFINITY {
                        continue;
                    }

                    let mut denominator = 0.0f32;
                    for k in 0..selections {
                        let score = scores[score_row + k];
                        if score != f32::NEG_INFINITY {
                            denominator += (score - maximum).exp();
                        }
                    }
                    denominator += (sink_value - maximum).exp();
                    if denominator == 0.0 || denominator.is_nan() {
                        return Err(error(format!(
                            "softmax denominator is invalid at [batch={b}, head={h}, query={s}]"
                        )));
                    }
                    let output_row =
                        flat4([b, s, h, 0], [batch, sequence, heads, dim], "output row")?;
                    for k in 0..selections {
                        let score = scores[score_row + k];
                        if score == f32::NEG_INFINITY {
                            continue;
                        }
                        let record = gathered_row
                            .checked_add(k)
                            .ok_or_else(|| error("gathered record offset overflow"))?;
                        let kv_row = record
                            .checked_mul(dim)
                            .ok_or_else(|| error("gathered KV offset overflow"))?;
                        let probability = (score - maximum).exp() / denominator;
                        for d in 0..dim {
                            output[output_row + d] += probability * gathered.values[kv_row + d];
                        }
                    }
                }
            }
        }
        write_dense_f32(&mut outputs[0], &output)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

/// Infer `Y=[B,S,N,D]` for the dense assembled-cache boundary.
pub fn infer_output_shape(
    query: &[usize],
    cache: &[usize],
    indices: &[usize],
    head_sink: &[usize],
    num_heads: usize,
    head_dim: usize,
) -> Result<Vec<usize>> {
    infer_output_shape_for_format(
        [query, cache, indices, head_sink],
        num_heads,
        head_dim,
        0,
        CacheFormat::F32,
    )
}

fn infer_output_shape_for_format(
    [query, cache, indices, head_sink]: [&[usize]; 4],
    num_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    cache_format: CacheFormat,
) -> Result<Vec<usize>> {
    let query = shape4("query", query)?;
    let cache = shape4("cache", cache)?;
    let indices = shape4("indices", indices)?;
    if query[2] != num_heads || query[3] != head_dim {
        return Err(error(format!(
            "query must end in [num_heads={num_heads}, head_dim={head_dim}], got {:?}",
            &query[2..]
        )));
    }
    let stored_width = cache_format.stored_width(head_dim, qk_rope_head_dim)?;
    if cache[0] != query[0] || cache[3] != stored_width {
        return Err(error(format!(
            "cache must have batch {} and stored record width {stored_width} for {cache_format:?}, got {cache:?}",
            query[0],
        )));
    }
    if indices[0] != query[0] || indices[1] != cache[1] || indices[2] != query[1] {
        return Err(error(format!(
            "indices must have [B,G,S]=[{},{},{}], got {:?}",
            query[0],
            cache[1],
            query[1],
            &indices[..3]
        )));
    }
    if head_sink != [num_heads] {
        return Err(error(format!(
            "head_sink must have shape [{num_heads}], got {head_sink:?}"
        )));
    }
    let output = query.to_vec();
    checked_layout(&output, std::mem::size_of::<f32>(), "Y")?;
    Ok(output)
}

fn dequantize_cache(
    view: &TensorView,
    stored_shape: [usize; 4],
    logical_width: usize,
    qk_rope_head_dim: usize,
    format: CacheFormat,
) -> Result<Vec<f32>> {
    if format == CacheFormat::F32 {
        return read_dense_f32(view, "cache");
    }
    require_dtype("cache", view.dtype, DataType::Uint8)?;
    let stored_width = format.stored_width(logical_width, qk_rope_head_dim)?;
    if stored_shape[3] != stored_width {
        return Err(error(format!(
            "cache stored record width must be {stored_width} for {format:?}, got {}",
            stored_shape[3]
        )));
    }
    checked_layout(&stored_shape, std::mem::size_of::<u8>(), "packed cache")?;
    let packed = to_dense_bytes(view)?;
    let record_count = checked_product(&stored_shape[..3], "packed cache record count")?;
    let output_elements = record_count
        .checked_mul(logical_width)
        .ok_or_else(|| error("dequantized cache element count overflow"))?;
    checked_layout(
        &[record_count, logical_width],
        std::mem::size_of::<f32>(),
        "dequantized cache",
    )?;
    let mut output = fallible_filled(output_elements, 0.0f32, "dequantized cache")?;
    let (block_size, block_bytes) = format
        .block_layout()
        .ok_or_else(|| error("packed cache format is missing its block layout"))?;
    let quantized_width = match format {
        CacheFormat::Fp8E4m3Block64 => logical_width
            .checked_sub(qk_rope_head_dim)
            .ok_or_else(|| error("qk_rope_head_dim exceeds logical cache width"))?,
        CacheFormat::Fp4E2m1Block32 => logical_width,
        CacheFormat::F32 => return Err(error("f32 cache reached packed dequantization path")),
    };
    let blocks_per_record = quantized_width
        .checked_div(block_size)
        .ok_or_else(|| error("cache blocks-per-record division failed"))?;

    for record in 0..record_count {
        let packed_record = record
            .checked_mul(stored_width)
            .ok_or_else(|| error("packed cache record offset overflow"))?;
        let output_record = record
            .checked_mul(logical_width)
            .ok_or_else(|| error("dequantized cache record offset overflow"))?;
        for block in 0..blocks_per_record {
            let packed_block = packed_record
                .checked_add(
                    block
                        .checked_mul(block_bytes)
                        .ok_or_else(|| error("packed cache block offset overflow"))?,
                )
                .ok_or_else(|| error("packed cache block start overflow"))?;
            let packed_values = packed_block
                .checked_add(1)
                .ok_or_else(|| error("packed cache value start overflow"))?;
            let packed_end = packed_block
                .checked_add(block_bytes)
                .ok_or_else(|| error("packed cache block end overflow"))?;
            let output_block = output_record
                .checked_add(
                    block
                        .checked_mul(block_size)
                        .ok_or_else(|| error("dequantized cache block offset overflow"))?,
                )
                .ok_or_else(|| error("dequantized cache block start overflow"))?;
            let output_end = output_block
                .checked_add(block_size)
                .ok_or_else(|| error("dequantized cache block end overflow"))?;
            let scale = *packed
                .get(packed_block)
                .ok_or_else(|| error("packed cache scale offset is out of bounds"))?;
            let values = packed
                .get(packed_values..packed_end)
                .ok_or_else(|| error("packed cache block is out of bounds"))?;
            let destination = output
                .get_mut(output_block..output_end)
                .ok_or_else(|| error("dequantized cache block is out of bounds"))?;
            match format {
                CacheFormat::F32 => {
                    return Err(error("f32 cache reached packed block decoding path"));
                }
                CacheFormat::Fp8E4m3Block64 => {
                    dequantize_fp8_e4m3_block(scale, values, destination)?
                }
                CacheFormat::Fp4E2m1Block32 => {
                    dequantize_fp4_e2m1_block(scale, values, destination)?
                }
            }
        }
        if format == CacheFormat::Fp8E4m3Block64 {
            let fp8_bytes = blocks_per_record
                .checked_mul(block_bytes)
                .ok_or_else(|| error("packed FP8 region width overflow"))?;
            let packed_tail = packed_record
                .checked_add(fp8_bytes)
                .ok_or_else(|| error("packed BF16 RoPE tail offset overflow"))?;
            let rope_bytes = qk_rope_head_dim
                .checked_mul(std::mem::size_of::<u16>())
                .ok_or_else(|| error("packed BF16 RoPE tail width overflow"))?;
            let packed_tail_end = packed_tail
                .checked_add(rope_bytes)
                .ok_or_else(|| error("packed BF16 RoPE tail end overflow"))?;
            let source = packed
                .get(packed_tail..packed_tail_end)
                .ok_or_else(|| error("packed BF16 RoPE tail is out of bounds"))?;
            let output_tail = output_record
                .checked_add(quantized_width)
                .ok_or_else(|| error("dequantized BF16 RoPE tail offset overflow"))?;
            let output_tail_end = output_tail
                .checked_add(qk_rope_head_dim)
                .ok_or_else(|| error("dequantized BF16 RoPE tail end overflow"))?;
            let destination = output
                .get_mut(output_tail..output_tail_end)
                .ok_or_else(|| error("dequantized BF16 RoPE tail is out of bounds"))?;
            for (bytes, value) in source.as_chunks::<2>().0.iter().zip(destination) {
                *value = half::bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32();
            }
        }
    }
    Ok(output)
}

struct AttentionBias {
    data: Vec<f32>,
    shape: Vec<usize>,
    padded_shape: [usize; 4],
    target: [usize; 4],
}

impl AttentionBias {
    fn new(view: &TensorView, target: [usize; 4]) -> Result<Self> {
        if view.dtype == DataType::Bool {
            return Err(unsupported(
                "boolean attention_bias semantics are deferred; use additive f32 bias",
            ));
        }
        require_dtype("attention_bias", view.dtype, DataType::Float32)?;
        if view.shape.len() > 4 {
            return Err(error(format!(
                "attention_bias rank must be <= 4, got {:?}",
                view.shape
            )));
        }
        checked_layout(view.shape, std::mem::size_of::<f32>(), "attention_bias")?;
        let mut padded_shape = [1usize; 4];
        padded_shape[4 - view.shape.len()..].copy_from_slice(view.shape);
        for axis in 0..4 {
            if padded_shape[axis] != 1 && padded_shape[axis] != target[axis] {
                return Err(error(format!(
                    "attention_bias shape {:?} is not broadcastable to {target:?}",
                    view.shape
                )));
            }
        }
        Ok(Self {
            data: read_dense_f32(view, "attention_bias")?,
            shape: view.shape.to_vec(),
            padded_shape,
            target,
        })
    }

    fn at(&self, b: usize, h: usize, s: usize, k: usize) -> Result<f32> {
        let target_index = [b, h, s, k];
        let mut offset = 0usize;
        for (&target_coordinate, &extent) in target_index.iter().zip(&self.padded_shape) {
            let coordinate = if extent == 1 { 0 } else { target_coordinate };
            offset = offset
                .checked_mul(extent)
                .and_then(|value| value.checked_add(coordinate))
                .ok_or_else(|| error("attention_bias offset overflow"))?;
        }
        self.data.get(offset).copied().ok_or_else(|| {
            error(format!(
                "attention_bias offset {offset} exceeds shape {:?} for target {:?}",
                self.shape, self.target
            ))
        })
    }
}

fn read_valid_lengths(view: &TensorView, batch: usize, cache_len: usize) -> Result<Vec<usize>> {
    if view.shape != [batch] {
        return Err(error(format!(
            "valid_lengths must have shape [{batch}], got {:?}",
            view.shape
        )));
    }
    let values = read_dense_indices(view, "valid_lengths")?;
    values
        .into_iter()
        .enumerate()
        .map(|(b, value)| {
            let value = usize::try_from(value)
                .map_err(|_| error(format!("valid_lengths[{b}] must be non-negative")))?;
            if value > cache_len {
                return Err(error(format!(
                    "valid_lengths[{b}]={value} exceeds cache length {cache_len}"
                )));
            }
            Ok(value)
        })
        .collect()
}

fn flat4(index: [usize; 4], shape: [usize; 4], what: &str) -> Result<usize> {
    index[0]
        .checked_mul(shape[1])
        .and_then(|value| value.checked_add(index[1]))
        .and_then(|value| value.checked_mul(shape[2]))
        .and_then(|value| value.checked_add(index[2]))
        .and_then(|value| value.checked_mul(shape[3]))
        .and_then(|value| value.checked_add(index[3]))
        .ok_or_else(|| error(format!("{what} offset overflow")))
}

fn shape4(name: &str, shape: &[usize]) -> Result<[usize; 4]> {
    shape
        .try_into()
        .map_err(|_| error(format!("{name} must be rank 4, got shape {shape:?}")))
}

fn required_positive_int(node: &Node, name: &str) -> Result<usize> {
    let value = node
        .attr(name)
        .and_then(|attribute| attribute.as_int())
        .ok_or_else(|| error(format!("missing required integer attribute {name}")))?;
    usize::try_from(value)
        .ok()
        .filter(|&value| value > 0)
        .ok_or_else(|| error(format!("{name} must be positive, got {value}")))
}

fn optional_nonnegative_int(node: &Node, name: &str, default: i64) -> Result<usize> {
    let value = node
        .attr(name)
        .map(|attribute| {
            attribute
                .as_int()
                .ok_or_else(|| error(format!("attribute {name} must be an integer")))
        })
        .transpose()?
        .unwrap_or(default);
    usize::try_from(value).map_err(|_| error(format!("{name} must be non-negative, got {value}")))
}

fn require_int_attr(node: &Node, name: &str, expected: i64) -> Result<()> {
    let value = node
        .attr(name)
        .map(|attribute| {
            attribute
                .as_int()
                .ok_or_else(|| error(format!("attribute {name} must be an integer")))
        })
        .transpose()?
        .unwrap_or(expected);
    if value != expected {
        return Err(error(format!("{name} must be {expected}, got {value}")));
    }
    Ok(())
}

fn require_dtype(name: &str, got: DataType, expected: DataType) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have dtype {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn unsupported(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("{OP}: Unsupported: {}", message.into()))
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("{OP}: {}", message.into()))
}

#[cfg(test)]
mod tests;
