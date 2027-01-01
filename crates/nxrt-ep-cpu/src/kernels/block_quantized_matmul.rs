//! Correctness-first `BlockQuantizedMatMul` for native GGUF block formats.
//!
//! The packed weight tensor keeps llama.cpp's serialized block layout. MXFP4
//! decoding follows OCP MX E2M1/E8M0 and llama.cpp's `block_mxfp4`; IQ
//! decoding follows llama.cpp's native super-block layouts and audited grids.
//! Default float32 arithmetic retains dense-cache and bounded decoded-row
//! execution. Explicit q8_0 activation arithmetic uses shared compressed integer
//! block dots and caller-owned activation scratch; it never selects dense-f32
//! compute based on cache admission.

use super::weight_cache::{
    WeightCache, WeightCacheStatus, WeightLoad, WeightPreparation, WeightSpec,
};

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorBacking, TensorMetadata, TensorMut, TensorView,
    WorkspaceLayout, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};
use nxrt_quantization::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XS_SIGNS, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    IQ4_NL_CODEBOOK,
};
use rayon::prelude::*;

use super::check_arity;
use super::decoded_projection::ProjectionScratch;
use super::matmul::dense_workspace;
#[cfg(test)]
use super::matmul::gemm_with_backend;
use super::packed_bytes::{PackedByteDigest, PackedByteSource};
use super::packed_projection::{self, PackedProjectionPlan, validate_format};
use super::projection_input::ProjectionInput;
use crate::dtype::write_dense_f32_narrow;
use nxrt_ep_ops::block_dequant::{decode_e2m1, decode_e8m0_scale};
use nxrt_ir::packed_arithmetic::ActivationArithmetic;

const OP: &str = "BlockQuantizedMatMul";
const DOMAIN: &str = nxrt_ir::RUNTIME_DOMAIN;

const MXFP4_QK: usize = 32;
const MXFP4_BLOCK_BYTES: usize = 17;
const IQ4_NL_QK: usize = 32;
const IQ4_NL_BLOCK_BYTES: usize = 18;
const IQ_SUPER_QK: usize = 256;
const IQ4_XS_BLOCK_BYTES: usize = 136;
const IQ3_S_BLOCK_BYTES: usize = 110;
const IQ3_XXS_BLOCK_BYTES: usize = 98;
const IQ2_S_BLOCK_BYTES: usize = 82;
const IQ2_XS_BLOCK_BYTES: usize = 74;
const IQ2_XXS_BLOCK_BYTES: usize = 66;
const IQ1_S_BLOCK_BYTES: usize = 50;
const IQ1_M_BLOCK_BYTES: usize = 56;
const Q2_K_BLOCK_BYTES: usize = 84;
const Q3_K_BLOCK_BYTES: usize = 110;
const Q5_K_BLOCK_BYTES: usize = 176;
const Q6_K_BLOCK_BYTES: usize = 210;
const Q8_0_QK: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;
const IQ1_S_DELTA: f32 = 0.125;
const IQ1_M_DELTA: f32 = 0.125;

pub static BLOCK_QUANT_MATMUL_CACHED_DENSE_TEST_HITS: AtomicUsize = AtomicUsize::new(0);
pub static BLOCK_QUANT_MATMUL_DENSE_EXPANSIONS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
static BLOCK_QUANTIZED_MATMUL_DENSE_F32_TEST_HITS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

// SIMD decoder uses doubled E2M1 integers with half the shared E8M0 scale.
const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

// Vendored byte-for-byte from llama.cpp commit b15ca938, ggml-common.h.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BlockFormat {
    Onnx(nxrt_ir::dequantize_packed::Format),
    Mxfp4,
    Iq4Nl,
    Iq4Xs,
    Iq3S,
    Iq3Xxs,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    Iq1S,
    Iq1M,
    Q2K,
    Q3K,
    Q5K,
    Q6K,
    Q8_0,
}

impl BlockFormat {
    pub(crate) fn parse_projection(value: &str) -> Result<Self> {
        if let Some(format) = nxrt_ir::dequantize_packed::Format::parse(value) {
            return Ok(
                super::dequantize_packed::projection_format(format).unwrap_or(Self::Onnx(format))
            );
        }
        Self::parse(value)
    }

    pub(super) fn parse(value: &str) -> Result<Self> {
        match value {
            "mxfp4" => Ok(Self::Mxfp4),
            "iq4_nl" => Ok(Self::Iq4Nl),
            "iq4_xs" => Ok(Self::Iq4Xs),
            "iq3_s" => Ok(Self::Iq3S),
            "iq3_xxs" => Ok(Self::Iq3Xxs),
            "iq2_s" => Ok(Self::Iq2S),
            "iq2_xs" => Ok(Self::Iq2Xs),
            "iq2_xxs" => Ok(Self::Iq2Xxs),
            "iq1_s" => Ok(Self::Iq1S),
            "iq1_m" => Ok(Self::Iq1M),
            "q2_k" => Ok(Self::Q2K),
            "q3_k" => Ok(Self::Q3K),
            "q5_k" => Ok(Self::Q5K),
            "q6_k" => Ok(Self::Q6K),
            "q8_0" => Ok(Self::Q8_0),
            _ => Err(error(format!(
                "unsupported format '{value}'; supported formats are mxfp4, iq4_nl, iq4_xs, iq3_s, iq3_xxs, iq2_s, iq2_xs, iq2_xxs, iq1_s, iq1_m, q2_k, q3_k, q5_k, q6_k, and q8_0"
            ))),
        }
    }

    pub(crate) fn qk(self) -> usize {
        match self {
            Self::Onnx(format) => format.block().0,
            Self::Mxfp4 => MXFP4_QK,
            Self::Iq4Nl => IQ4_NL_QK,
            Self::Iq4Xs
            | Self::Iq3S
            | Self::Iq3Xxs
            | Self::Iq2S
            | Self::Iq2Xs
            | Self::Iq2Xxs
            | Self::Iq1S
            | Self::Iq1M
            | Self::Q2K
            | Self::Q3K
            | Self::Q5K
            | Self::Q6K => IQ_SUPER_QK,
            Self::Q8_0 => Q8_0_QK,
        }
    }

    pub(crate) fn block_bytes(self) -> usize {
        match self {
            Self::Onnx(format) => format.block().1,
            Self::Mxfp4 => MXFP4_BLOCK_BYTES,
            Self::Iq4Nl => IQ4_NL_BLOCK_BYTES,
            Self::Iq4Xs => IQ4_XS_BLOCK_BYTES,
            Self::Iq3S => IQ3_S_BLOCK_BYTES,
            Self::Iq3Xxs => IQ3_XXS_BLOCK_BYTES,
            Self::Iq2S => IQ2_S_BLOCK_BYTES,
            Self::Iq2Xs => IQ2_XS_BLOCK_BYTES,
            Self::Iq2Xxs => IQ2_XXS_BLOCK_BYTES,
            Self::Iq1S => IQ1_S_BLOCK_BYTES,
            Self::Iq1M => IQ1_M_BLOCK_BYTES,
            Self::Q2K => Q2_K_BLOCK_BYTES,
            Self::Q3K => Q3_K_BLOCK_BYTES,
            Self::Q5K => Q5_K_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
        }
    }

    #[cfg(test)]
    pub(super) fn scalar_decoder(self) -> fn(&[u8], &mut [f32]) {
        self.base_decoder::<true>()
    }

    fn base_decoder<const REFERENCE: bool>(self) -> fn(&[u8], &mut [f32]) {
        match self {
            Self::Onnx(format) => super::dequantize_packed::decoder(format),
            Self::Mxfp4 if REFERENCE => decode_mxfp4_block,
            Self::Mxfp4 => decode_mxfp4_base,
            Self::Iq4Nl => decode_iq4_nl_block::<REFERENCE>,
            Self::Iq4Xs => decode_iq4_xs_block::<REFERENCE>,
            Self::Iq3S => decode_iq3_s_block::<REFERENCE>,
            Self::Iq3Xxs => decode_iq3_xxs_block::<REFERENCE>,
            Self::Iq2S => decode_iq2_s_block::<REFERENCE>,
            Self::Iq2Xs => decode_iq2_xs_block::<REFERENCE>,
            Self::Iq2Xxs => decode_iq2_xxs_block::<REFERENCE>,
            Self::Iq1S => decode_iq1_s_block::<REFERENCE>,
            Self::Iq1M => decode_iq1_m_block::<REFERENCE>,
            Self::Q2K => decode_q2_k_block,
            Self::Q3K => decode_q3_k_block,
            Self::Q5K => decode_q5_k_block,
            Self::Q6K => decode_q6_k_block,
            Self::Q8_0 => decode_q8_0_block,
        }
    }

    pub(super) fn decoder(self) -> fn(&[u8], &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return match self {
                Self::Mxfp4 => decode_mxfp4_block_avx2_dispatch,
                Self::Iq4Nl => decode_iq4_nl_block_avx2_dispatch,
                Self::Iq4Xs => decode_iq4_xs_block_avx2_dispatch,
                _ => self.base_decoder::<false>(),
            };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return match self {
                Self::Mxfp4 => decode_mxfp4_block_neon_dispatch,
                Self::Iq4Nl => decode_iq4_nl_block_neon_dispatch,
                Self::Iq4Xs => decode_iq4_xs_block_neon_dispatch,
                Self::Iq3S => decode_iq3_s_neon_dispatch,
                _ => self.base_decoder::<false>(),
            };
        }
        self.base_decoder::<false>()
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct InputStaging {
    activation: usize,
    bias: usize,
}

impl InputStaging {
    fn for_sources(
        rows: usize,
        activation: &ProjectionInput<'_>,
        bias: Option<&ProjectionInput<'_>>,
    ) -> Self {
        if rows == 0 {
            return Self::default();
        }
        Self {
            activation: activation.staging_elements(),
            bias: bias.map_or(0, ProjectionInput::staging_elements),
        }
    }
}

enum DenseAdmission {
    Streamed,
    Required {
        bytes: usize,
        ticket: Option<WeightPreparation<DenseWeightCacheKey, Vec<f32>>>,
    },
}
struct PreparedProjection {
    rows: usize,
    packed_bytes: usize,
    staging: InputStaging,
    minimum: WorkspaceLayout<5>,
    preferred: WorkspaceLayout<5>,
    matrix: Option<dense_workspace::Plan>,
    result_elements: usize,
    projection: PackedProjectionPlan,
    dense: DenseAdmission,
}
impl PreparedProjection {
    fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(self.minimum.bytes() as u64),
            alignment: self.minimum.alignment(),
            ..WorkspaceRequirement::NONE
        }
    }

    fn layout(&self, workspace: Option<WorkspaceView>) -> WorkspaceLayout<5> {
        if self.preferred.bind(workspace).is_ok() {
            self.preferred
        } else {
            self.minimum
        }
    }

    fn preparation(&self) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        Ok(match self.dense {
            DenseAdmission::Streamed => {
                nxrt_ep_api::WorkspaceExecutionPreparation::Ready(self.requirement())
            }
            DenseAdmission::Required { .. } => {
                nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(
                    nxrt_ep_api::HostAdmissionRequirement::new(self.requirement())?,
                )
            }
        })
    }
}

/// Optional fused unary activation epilogue applied on L1/L2-hot output strips
/// of `BlockQuantizedMatMul`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum PackedEpilogue {
    #[default]
    None,
    GeluErf,
    GeluTanh,
    Silu,
}

impl PackedEpilogue {
    pub(crate) fn parse_optional(node: &Node) -> Result<Self> {
        match node.attr("epilogue") {
            None => Ok(Self::None),
            Some(attr) => match attr.as_str() {
                Some("none") => Ok(Self::None),
                Some("gelu_erf") => Ok(Self::GeluErf),
                Some("gelu_tanh") => Ok(Self::GeluTanh),
                Some("silu") => Ok(Self::Silu),
                Some(other) => Err(error(format!(
                    "unsupported BlockQuantizedMatMul epilogue '{other}'; expected 'none', 'gelu_erf', 'gelu_tanh', or 'silu'"
                ))),
                None => Err(error("attribute 'epilogue' must be a UTF-8 string")),
            },
        }
    }

    #[inline]
    pub(crate) fn apply_in_place(self, buf: &mut [f32]) {
        if buf.is_empty() || matches!(self, Self::None) {
            return;
        }
        const PAR_CHUNK: usize = 4096;
        let eval_chunk = |slice: &mut [f32]| {
            let mut tmp = [0.0f32; 512];
            for sub in slice.chunks_mut(512) {
                let n = sub.len();
                tmp[..n].copy_from_slice(sub);
                match self {
                    Self::None => {}
                    Self::GeluErf => {
                        super::simd_activations::erf_gelu_f32_slice(&tmp[..n], sub);
                    }
                    Self::GeluTanh => {
                        super::simd_activations::tanh_gelu_f32_slice(&tmp[..n], sub);
                    }
                    Self::Silu => {
                        super::activations::silu_f32_chunk(&tmp[..n], sub);
                    }
                }
            }
        };
        let pool_width = super::decoded_projection::active_projection_pool_width();
        if buf.len() >= PAR_CHUNK * 2 && pool_width > 1 {
            #[derive(Clone, Copy)]
            struct SendF32Ptr(*mut f32);
            // SAFETY: Each tile `idx` accesses the disjoint slice
            // `[idx * PAR_CHUNK .. ((idx + 1) * PAR_CHUNK).min(len)]`, and
            // `run_bounded_fused_tiles` blocks synchronously before returning.
            unsafe impl Send for SendF32Ptr {}
            unsafe impl Sync for SendF32Ptr {}

            let len = buf.len();
            let num_tiles = len.div_ceil(PAR_CHUNK);
            let base = SendF32Ptr(buf.as_mut_ptr());
            run_bounded_fused_tiles(pool_width, num_tiles, |idx| {
                let ptr = base;
                let start = idx * PAR_CHUNK;
                let count = (len - start).min(PAR_CHUNK);
                // SAFETY: `start + count <= len`, and every `idx` in `0..num_tiles`
                // is claimed at most once by `run_bounded_fused_tiles`.
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr.0.add(start), count) };
                eval_chunk(slice);
            });
        } else {
            eval_chunk(buf);
        }
    }
}

struct BlockNodeState {
    cache: WeightCache<DenseWeightCacheKey>,
    /// Persistent explicit-q8_k Q4_K rows8 repack, governed like derived
    /// weights; pressure reclaim or a declined grant falls back to the
    /// original-layout tiled dots.
    rows8: WeightCache<Rows8Key, Vec<u8>>,
    identity: DenseWeightIdentity,
    epilogue: PackedEpilogue,
}
impl BlockNodeState {
    #[cfg(test)]
    fn new(cache: WeightCache<DenseWeightCacheKey>) -> Arc<Self> {
        Self::with_epilogue(cache, PackedEpilogue::None)
    }

    fn with_epilogue(
        cache: WeightCache<DenseWeightCacheKey>,
        epilogue: PackedEpilogue,
    ) -> Arc<Self> {
        let rows8 = WeightCache::new(cache.memory().clone(), usize::MAX);
        Arc::new(Self {
            cache,
            rows8,
            identity: Default::default(),
            epilogue,
        })
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(super) struct Rows8Key {
    source: Arc<DenseWeightCacheKey>,
    bytes: usize,
}
impl super::weight_cache::WeightCacheKey for Rows8Key {
    fn weight_bytes(&self) -> Result<usize> {
        Ok(self.bytes)
    }
}

/// The cached rows8 repack for `key`, else one governed load that repacks
/// `packed`; a declined grant returns `None` (callers use original-layout
/// dots) and retains nothing.
fn load_rows8(
    cache: &WeightCache<Rows8Key, Vec<u8>>,
    key: &Rows8Key,
    arithmetic: ActivationArithmetic,
    format: BlockFormat,
    packed: &[u8],
    k: usize,
    n: usize,
) -> Result<Option<Arc<super::weight_cache::GrantedWeight<Vec<u8>>>>> {
    if let Some(weight) = cache.get(key) {
        return Ok(Some(weight));
    }
    match cache.load_group(&[WeightSpec::cached(key)?], |_, target| {
        packed_projection::q8_k_rows8::repack_for(arithmetic, format, packed, k, n, target)
    })? {
        WeightLoad::Ready(mut loaded) => Ok(Some(loaded.weights.remove(0))),
        WeightLoad::Declined(reason) => {
            let bytes = key.bytes;
            nxrt_ep_api::record_kernel_variant!(
                "packed_projection.q8_k.rows8_declined",
                "persistent rows8 repack grant of {bytes} bytes declined: {reason}; using original-layout tiled dots"
            );
            Ok(None)
        }
    }
}

/// Governed persistent rows8 repack for one explicit integer (`q8_k` / `q8_0`)
/// weight slot of a fused operator bank: the same identity, [`Rows8Key`] and
/// derived-weight admission as standalone BlockQuantizedMatMul, owned per bank
/// so each constant bank weight is repacked at most once.
pub(super) struct Rows8Bank {
    identity: DenseWeightIdentity,
    cache: WeightCache<Rows8Key, Vec<u8>>,
    arithmetic: ActivationArithmetic,
    format: BlockFormat,
    k: usize,
    n: usize,
    bytes: usize,
}
impl Rows8Bank {
    pub(super) fn can_share_with(&self, other: &Self) -> Result<bool> {
        if (self.arithmetic, self.format, self.k, self.n)
            != (other.arithmetic, other.format, other.k, other.n)
        {
            return Ok(false);
        }
        if !self.cache.shares_source_with(&other.cache) {
            return Err(error(
                "cannot adopt packed weight repacks from a different derived-weight grant source; create shape variants from clones of the same CpuMemoryResources",
            ));
        }
        Ok(true)
    }

    /// `None` unless `arithmetic`/`format`/`k`/`n` admit the rows8 repack.
    pub(super) fn new(
        memory: crate::DerivedWeightMemory,
        arithmetic: ActivationArithmetic,
        format: BlockFormat,
        k: usize,
        n: usize,
    ) -> Option<Self> {
        let bytes = packed_projection::q8_k_rows8::bytes_for(arithmetic, format, k, n)?;
        Some(Self {
            identity: Default::default(),
            cache: WeightCache::new(memory, usize::MAX),
            arithmetic,
            format,
            k,
            n,
            bytes,
        })
    }

    /// The repack of the constant weight `view` (whose host bytes are
    /// `packed`), built once per weight identity; `None` when the governed
    /// grant declines.
    pub(super) fn weight(
        &self,
        op: &'static str,
        view: &TensorView,
        packed: &[u8],
    ) -> Result<Option<Arc<super::weight_cache::GrantedWeight<Vec<u8>>>>> {
        let key = Rows8Key {
            source: self
                .identity
                .resolve(view, self.format, self.k, self.n, 0, None, || {
                    PackedByteSource::full(op, view)?.digest()
                })?,
            bytes: self.bytes,
        };
        load_rows8(
            &self.cache,
            &key,
            self.arithmetic,
            self.format,
            packed,
            self.k,
            self.n,
        )
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize) {
        self.cache.stats()
    }

    #[cfg(test)]
    pub(super) fn activity(&self) -> (usize, usize) {
        self.cache.activity()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockStateParameters {
    k: usize,
    n: usize,
    format: BlockFormat,
    arithmetic: ActivationArithmetic,
    epilogue: PackedEpilogue,
    cache_bytes: usize,
}
struct SharedBlockWeightState {
    parameters: BlockStateParameters,
    state: Arc<BlockNodeState>,
}

pub struct BlockQuantizedMatMulKernel {
    backend: crate::backend::CpuBackend,
    k: usize,
    n: usize,
    format: BlockFormat,
    arithmetic: ActivationArithmetic,
    packed_b_constant: bool,
    prepared_projection: std::cell::RefCell<Option<PreparedProjection>>,
    node_state: Arc<BlockNodeState>,
}

pub struct BlockQuantizedMatMulFactory {
    backend: crate::backend::CpuBackend,
    memory: crate::DerivedWeightMemory,
    cache_bytes: usize,
}

pub(crate) fn packed_matmul_layout(name: &str) -> Option<(usize, usize)> {
    let format = BlockFormat::parse_projection(name).ok()?;
    Some((format.qk(), format.block_bytes()))
}

/// Whether this CPU kernel implements explicit `arithmetic` for a projection
/// weight format string.
pub(crate) fn implements_packed_arithmetic(arithmetic: ActivationArithmetic, name: &str) -> bool {
    BlockFormat::parse_projection(name)
        .is_ok_and(|format| validate_format(arithmetic, format).is_ok())
}

impl BlockQuantizedMatMulFactory {
    pub(super) fn new(
        memory: crate::DerivedWeightMemory,
        cache_bytes: usize,
        backend: crate::backend::CpuBackend,
    ) -> Self {
        Self {
            backend,
            memory,
            cache_bytes,
        }
    }
}

impl KernelFactory for BlockQuantizedMatMulFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        _shapes: &[nxrt_ir::Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        packed_configuration(node).err().map(|e| e.to_string())
    }
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let k = required_positive_attr(node, "K")?;
        let n = required_positive_attr(node, "N")?;

        let (format, arithmetic, epilogue) = packed_configuration(node)?;

        Ok(Box::new(BlockQuantizedMatMulKernel {
            backend: self.backend,
            k,
            n,
            format,
            arithmetic,
            packed_b_constant: false,
            prepared_projection: std::cell::RefCell::new(None),
            node_state: BlockNodeState::with_epilogue(
                WeightCache::new(
                    self.memory.clone(),
                    if node
                        .attr(nxrt_optimizer::quantized_matmul::STREAM_DECODED_ROWS)
                        .and_then(|a| a.as_int())
                        == Some(1)
                    {
                        0
                    } else {
                        self.cache_bytes
                    },
                ),
                epilogue,
            ),
        }))
    }
}

fn packed_configuration(
    node: &Node,
) -> Result<(BlockFormat, ActivationArithmetic, PackedEpilogue)> {
    let arithmetic = ActivationArithmetic::from_node(node).map_err(error)?;
    let format = node
        .attr("format")
        .ok_or_else(|| error("missing required string attribute 'format'"))?
        .as_str()
        .ok_or_else(|| error("attribute 'format' must be a UTF-8 string"))
        .and_then(BlockFormat::parse_projection)?;
    validate_format(arithmetic, format)?;
    let epilogue = PackedEpilogue::parse_optional(node)?;
    if epilogue != PackedEpilogue::None && arithmetic != ActivationArithmetic::Float32 {
        return Err(error(format!(
            "BlockQuantizedMatMul epilogue {:?} currently requires activation_arithmetic='float32', got '{}'; integer epilogue executor is not wired",
            epilogue,
            arithmetic.name()
        )));
    }
    Ok((format, arithmetic, epilogue))
}

mod execution;

mod dense;
pub(super) use dense::*;

mod projection;
pub(super) use projection::*;

pub(super) use fused_fp32::run_indexed_tiles;

mod dequant;
use dequant::*;

mod q8;
#[cfg(target_arch = "aarch64")]
pub(crate) use q8::direct_q8_bank;
use q8::*;
#[cfg(target_arch = "aarch64")]
pub(super) use q8::{project_q8_0_f32_neon, uses_q8_0_f32_neon};

pub(super) fn required_positive_attr(node: &Node, name: &str) -> Result<usize> {
    let value = optional_int_attr(node, name)?
        .ok_or_else(|| error(format!("missing required integer attribute '{name}'")))?;
    if value <= 0 {
        return Err(error(format!(
            "attribute '{name}' must be positive, got {value}"
        )));
    }
    Ok(value as usize)
}

pub(super) fn optional_int_attr(node: &Node, name: &str) -> Result<Option<i64>> {
    match node.attr(name) {
        Some(attribute) => attribute
            .as_int()
            .map(Some)
            .ok_or_else(|| error(format!("attribute '{name}' must be an integer"))),
        None => Ok(None),
    }
}

fn require_dtype(name: &str, got: DataType, expected: DataType) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have dtype {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn require_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have shape {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("{DOMAIN}::{OP}: {}", message.into()))
}

#[cfg(test)]
/// Build a decodable packed projection tensor `[experts, out_features,
/// ceil(in_features/qk), block_bytes]` for an arbitrary native format. Each
/// block is filled with a deterministic byte pattern plus the format's own
/// scale header so every decoder accepts it. This is the fixture that lets a
/// single projection carry its own qtype/block width independently of the
/// other projections (the whole point of the mixed-projection ABI).
pub(super) fn packed_for_format(
    format: BlockFormat,
    experts: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<u8> {
    let block_bytes = format.block_bytes();
    let blocks_per_row = in_features.div_ceil(format.qk());
    let mut packed = vec![0u8; experts * out_features * blocks_per_row * block_bytes];
    for (block_index, block) in packed.chunks_exact_mut(block_bytes).enumerate() {
        for (index, byte) in block.iter_mut().enumerate() {
            *byte = block_index.wrapping_mul(29).wrapping_add(index * 17) as u8;
        }
        match format {
            BlockFormat::Mxfp4 => block[0] = 127,
            BlockFormat::Iq1M => {
                // The f16 scale is distributed over four high nibbles.
                let bits = half::f16::from_f32(0.125).to_bits();
                for group in 0..4 {
                    let scale = ((bits >> (4 * group)) & 0xf) << 12;
                    block[48 + 2 * group..50 + 2 * group].copy_from_slice(&scale.to_le_bytes());
                }
            }
            BlockFormat::Q2K => {
                block[80..82].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
                block[82..84].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
            }
            BlockFormat::Q3K => {
                block[108..110].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes())
            }
            BlockFormat::Q5K => {
                block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes());
                block[2..4].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
            }
            BlockFormat::Q6K => {
                block[208..210].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes())
            }
            _ => block[..2].copy_from_slice(&half::f16::from_f32(0.125).to_le_bytes()),
        }
    }
    packed
}

// Test-only observation of actual metadata planning, scoped to the calling
// thread so unrelated parallel tests cannot turn a warm-cache check into noise.
#[cfg(test)]
thread_local! {
    static WORKSPACE_METADATA_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests;

mod fused_fp32;

#[cfg(target_arch = "aarch64")]
mod q8_0_neon_prefill;

#[cfg(test)]
mod packed_dot_contract;

#[cfg(test)]
mod q8_execution_tests;

#[cfg(test)]
mod output_workspace_tests;
