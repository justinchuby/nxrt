use std::collections::BTreeMap;

use nxrt_ep_api::KernelFactory;
use nxrt_ir::dequantize_packed::Format;
use nxrt_ir::{Attribute, DataType, Node, RUNTIME_DOMAIN};

use super::*;
use crate::kernels::activations::silu_f32_slice;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut st = seed;
    (0..len)
        .map(|_| {
            let bits = (splitmix64(&mut st) >> 40) as i32 - (1 << 23);
            (bits as f32) * (1.0 / (1 << 22) as f32)
        })
        .collect()
}

fn rand_packed(fmt: BlockFormat, k: usize, n: usize, seed: u64) -> Vec<u8> {
    let mut st = seed;
    let blocks = k.div_ceil(fmt.qk());
    let bbytes = fmt.block_bytes();
    let mut out = vec![0u8; n * blocks * bbytes];
    for b in 0..(n * blocks) {
        let chunk = &mut out[b * bbytes..(b + 1) * bbytes];
        for byte in chunk.iter_mut() {
            *byte = (splitmix64(&mut st) & 0xFF) as u8;
        }
        // Format-aware finite f16 scale headers around `0x2c00` (~0.03125) so all
        // F32/F16/BF16 numerical outputs stay strictly finite without f16 overflow.
        let h0 = 0x2C00u16.wrapping_add((splitmix64(&mut st) & 0x03FF) as u16);
        let h1 = 0x2800u16.wrapping_add((splitmix64(&mut st) & 0x03FF) as u16);
        match fmt {
            BlockFormat::Q6K | BlockFormat::Onnx(Format::Q6K) => {
                chunk[208..210].copy_from_slice(&h0.to_le_bytes());
            }
            BlockFormat::Onnx(Format::Q4K)
            | BlockFormat::Q5K
            | BlockFormat::Onnx(Format::Q5K)
            | BlockFormat::Onnx(Format::Q4_1)
            | BlockFormat::Onnx(Format::Q5_1) => {
                chunk[0..2].copy_from_slice(&h0.to_le_bytes());
                chunk[2..4].copy_from_slice(&h1.to_le_bytes());
            }
            BlockFormat::Onnx(Format::Q2K) => {
                chunk[80..82].copy_from_slice(&h0.to_le_bytes());
                chunk[82..84].copy_from_slice(&h1.to_le_bytes());
            }
            BlockFormat::Onnx(Format::Q3K) => {
                chunk[108..110].copy_from_slice(&h0.to_le_bytes());
            }
            _ => {
                chunk[0..2].copy_from_slice(&h0.to_le_bytes());
            }
        }
    }
    out
}

fn ref_project(
    fmt: BlockFormat,
    packed: &[u8],
    x: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let meta = PackedProjectionRows::new(fmt, packed, x, rows, k, n, bias).unwrap();
    let mut out = vec![0.0f32; rows * n];
    unsafe {
        project_col_strip_serial(
            fmt,
            meta,
            x,
            rows,
            false,
            &mut [],
            bias,
            0,
            n,
            n,
            0,
            out.as_mut_ptr(),
        )
        .unwrap();
    }
    out
}

fn make_node(op_type: &str, attrs: BTreeMap<String, Attribute>) -> Node {
    let mut node = Node::new(nxrt_ir::NodeId(0), op_type, Vec::new(), Vec::new());
    node.name = op_type.to_string();
    node.set_domain(RUNTIME_DOMAIN);
    node.version = Some(1);
    node.attributes.extend(attrs);
    node
}

fn view_f32<'a>(data: &'a [f32], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        nxrt_ep_api::DevicePtr(data.as_ptr().cast()),
        DataType::Float32,
        shape,
        strides,
        nxrt_ep_api::DeviceId::cpu(),
    )
}

fn view_u8<'a>(data: &'a [u8], shape: &'a [usize], strides: &'a [i64]) -> TensorView<'a> {
    TensorView::new(
        nxrt_ep_api::DevicePtr(data.as_ptr().cast()),
        DataType::Uint8,
        shape,
        strides,
        nxrt_ep_api::DeviceId::cpu(),
    )
}

fn mut_f32<'a>(data: &'a mut [f32], shape: &'a [usize], strides: &'a [i64]) -> TensorMut<'a> {
    TensorMut::new(
        nxrt_ep_api::DevicePtrMut(data.as_mut_ptr().cast()),
        DataType::Float32,
        shape,
        strides,
        nxrt_ep_api::DeviceId::cpu(),
    )
}

trait TestElem {
    const DTYPE: DataType;
}
impl TestElem for f32 {
    const DTYPE: DataType = DataType::Float32;
}
impl TestElem for u8 {
    const DTYPE: DataType = DataType::Uint8;
}

fn test_view<'a, T: TestElem>(
    data: &'a [T],
    shape: &'a [usize],
    strides: &'a [i64],
) -> TensorView<'a> {
    TensorView::new(
        nxrt_ep_api::DevicePtr(data.as_ptr().cast()),
        T::DTYPE,
        shape,
        strides,
        nxrt_ep_api::DeviceId::cpu(),
    )
}

/// Dense f32 output view; the contiguous strides are leaked (test-only).
fn test_mut<'a>(data: &'a mut [f32], shape: &'a [usize]) -> TensorMut<'a> {
    let strides: &'static [i64] = Box::leak(
        nxrt_ir::compute_contiguous_strides(shape)
            .expect("test output shape has contiguous strides")
            .into_boxed_slice(),
    );
    mut_f32(data, shape, strides)
}

/// Streamed standalone Float32 bank reference matching non-constant
/// `BlockQuantizedMatMul` dispatch (including aarch64 `project_q8_0_f32_neon`
/// for Q8_0).
fn ref_standalone_float32_bank(
    fmt: BlockFormat,
    packed: &[u8],
    x: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    #[cfg(target_arch = "aarch64")]
    if crate::kernels::block_quantized_matmul::uses_q8_0_f32_neon(fmt, k) {
        let mut out = vec![0.0f32; rows * n];
        unsafe {
            crate::kernels::block_quantized_matmul::project_q8_0_f32_neon(
                packed, x, rows, k, n, bias, &mut out,
            );
        }
        return out;
    }
    ref_project(fmt, packed, x, rows, k, n, bias)
}

/// Standalone BlockQuantizedMatMul projection under explicit `arithmetic`.
fn ref_project_arithmetic(
    arithmetic: ActivationArithmetic,
    fmt: BlockFormat,
    packed: &[u8],
    x: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    use crate::kernels::packed_projection::PackedProjectionPlan;
    let plan = PackedProjectionPlan::for_current_pool(arithmetic);
    let mut backing = vec![0f32; plan.layout(rows, k, n).unwrap().bytes().div_ceil(4)];
    let mut scratch =
        crate::kernels::decoded_projection::ProjectionScratch::test_binding(&mut backing);
    let mut out = vec![f32::NAN; rows * n];
    plan.project(fmt, packed, x, rows, k, n, bias, &mut scratch, &mut out)
        .unwrap();
    out
}

/// Random packed weights whose Q6_K f16 super-block scales are finite.
/// Test-only owned quantization of `rows` activation rows.
fn quantize_rows(
    op: &str,
    dot: IntegerRowDot,
    x: &[f32],
    rows: usize,
    k: usize,
) -> Result<(Vec<u8>, usize)> {
    let (stride, bytes) = quantized_geometry(op, dot, rows, k)?;
    let mut out = vec![0; bytes];
    quantize_rows_into(dot, x, rows, k, stride, &mut out)?;
    Ok((out, stride))
}

fn rand_packed_finite(fmt: BlockFormat, k: usize, n: usize, seed: u64) -> Vec<u8> {
    let mut packed = rand_packed(fmt, k, n, seed);
    if fmt == BlockFormat::Q6K {
        for block in packed.chunks_exact_mut(fmt.block_bytes()) {
            let tail = block.len() - 2;
            block[tail..].copy_from_slice(&0x2c00u16.to_le_bytes());
        }
    }
    packed
}

fn integer_node_attrs(base: ActivationArithmetic, banks: &[&str]) -> BTreeMap<String, Attribute> {
    let mut attrs = BTreeMap::new();
    attrs.insert(
        "activation_arithmetic".into(),
        Attribute::String(base.name().as_bytes().to_vec()),
    );
    attrs.insert(
        "block_layout_version".into(),
        Attribute::Int(base.layout_version()),
    );
    attrs.insert(
        BANK_ARITHMETICS_ATTR.into(),
        Attribute::Strings(banks.iter().map(|m| m.as_bytes().to_vec()).collect()),
    );
    attrs
}

fn integer_strip_rows8_matches_original_layout_strip(
    fmt: BlockFormat,
    k: usize,
    n: usize,
    rows: usize,
    seed: u64,
) {
    use crate::kernels::packed_projection::q8_k_rows8;
    let dot = IntegerRowDot::new(ActivationArithmetic::Q8K, fmt)
        .unwrap()
        .unwrap();
    let packed = rand_packed_finite(fmt, k, n, seed);
    let row_bytes = k.div_ceil(fmt.qk()) * fmt.block_bytes();
    let mut rows8 = vec![0u8; q8_k_rows8::bytes_for(ActivationArithmetic::Q8K, fmt, k, n).unwrap()];
    q8_k_rows8::repack_for(ActivationArithmetic::Q8K, fmt, &packed, k, n, &mut rows8).unwrap();
    let x = rand_f32(rows * k, seed + 1);
    let (acts, stride) = quantize_rows("test", dot, &x, rows, k).unwrap();
    for features in [0..n, 3..n, 9..16, 5..6, 8..16, 16..n, 13..19] {
        let mut expected = vec![None; rows * n];
        dot.strip(
            &packed,
            row_bytes,
            &acts,
            stride,
            rows,
            features.clone(),
            |row, feature, v| {
                assert!(expected[row * n + feature].replace(v.to_bits()).is_none());
            },
        )
        .unwrap();
        let mut got = vec![None; rows * n];
        dot.strip_rows8(
            &packed,
            &rows8,
            row_bytes,
            n,
            &acts,
            stride,
            rows,
            features.clone(),
            |row, feature, v| {
                assert!(
                    got[row * n + feature].replace(v.to_bits()).is_none(),
                    "{features:?}: row={row} feature={feature} emitted twice"
                );
            },
        )
        .unwrap();
        assert_eq!(got, expected, "{features:?}");
        for row in 0..rows {
            for feature in 0..n {
                assert_eq!(
                    got[row * n + feature].is_some(),
                    features.contains(&feature),
                    "{features:?}: row={row} feature={feature}"
                );
            }
        }
    }
}

/// Binds `run` to a poisoned exact-size workspace and to one that is one
/// byte short: the exact binding must reproduce the owned-scratch bits,
/// and a present undersized binding must be refused rather than silently
/// replaced by owned scratch.
fn assert_exact_workspace_and_short_refusal(
    label: &str,
    bytes: usize,
    owned: &[u32],
    mut run: impl FnMut(WorkspaceView) -> Result<Vec<u32>>,
) {
    assert!(bytes > 0, "{label}: the layout must declare workspace");
    let mut backing = vec![f32::from_bits(0x7fc0_dead); bytes.div_ceil(4)];
    let exact = WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
        bytes,
    );
    assert_eq!(
        run(exact).unwrap(),
        owned,
        "{label}: exact-size workspace must match owned scratch bits"
    );
    let short = WorkspaceView::new(
        nxrt_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
        bytes - 1,
    );
    let err = run(short)
        .expect_err("a present undersized workspace must be refused")
        .to_string();
    assert!(err.contains("workspace needs"), "{label}: {err}");
}

mod integer;
mod multi;
mod shortconv;
mod swiglu;
