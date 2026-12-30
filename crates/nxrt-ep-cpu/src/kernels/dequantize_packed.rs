//! Standalone DequantizePacked-29. GGML-derived decoding is covered
//! by the MIT notice in nxrt-quantization.

#[cfg(test)]
use nxrt_ep_api::WorkspaceView;
use nxrt_ep_api::{
    CapacityRange, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceExecutionPreparation, WorkspaceLayout, WorkspacePreparation,
    WorkspaceRequirement,
};
use nxrt_ir::dequantize_packed::{Format, Metadata};
use nxrt_ir::{DataType, DeviceType, Node};
use std::{alloc::Layout, mem::MaybeUninit};

use super::block_quantized_matmul::BlockFormat;

pub(super) struct Factory;

struct PackedKernel(Metadata);

fn invalid(detail: String) -> EpError {
    EpError::KernelFailed(format!("DequantizePacked: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(PackedKernel(
            Metadata::from_node(node).map_err(invalid)?,
        )))
    }
}

impl PackedKernel {
    fn layout(&self, packed: &TensorView, output: &TensorMut) -> Result<WorkspaceLayout<1>> {
        self.0
            .validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        self.0
            .validate_output(output.dtype, output.shape)
            .map_err(invalid)?;
        let stage = packed_output_overlaps(
            "DequantizePacked",
            packed,
            output,
            self.0.packed_bytes(),
            self.0.output_bytes(),
        )?;
        let bytes = if stage { self.0.output_bytes() } else { 0 };
        let region = Layout::array::<u8>(bytes).map_err(|_| {
            invalid(format!(
                "decoded output needs {bytes} bytes beyond host capacity; reduce decoded dimensions"
            ))
        })?;
        WorkspaceLayout::new([region]).map_err(|error| {
            invalid(format!(
                "cannot plan output workspace: {error}; reduce decoded dimensions"
            ))
        })
    }
}

impl Kernel for PackedKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let ([packed], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "expected one packed input and one output; bind both tensor slots".into(),
            ));
        };
        self.0
            .validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        if let OutputMetadata::Tensor { dtype, shape } = output {
            self.0.validate_output(*dtype, shape).map_err(invalid)?;
        }
        // Packed/Y overlap depends on actual origins, never cached metadata.
        Ok(WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let ([packed], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "expected one packed input and one output; bind both tensor slots".into(),
            ));
        };
        let layout = self.layout(packed, output)?;
        Ok(WorkspaceExecutionPreparation::Ready(WorkspaceRequirement {
            capacity: CapacityRange::exact(layout.bytes() as u64),
            alignment: layout.alignment(),
            ..WorkspaceRequirement::NONE
        }))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        super::check_arity("DequantizePacked", inputs, outputs, 1, 1, 1)?;
        let x = &inputs[0];
        let y = &mut outputs[0];
        let metadata = &self.0;
        let layout = self.layout(x, y)?;
        if x.device.device_type != DeviceType::Cpu || y.device.device_type != DeviceType::Cpu {
            return Err(invalid("CPU kernel requires host input and output buffers; explicitly transfer tensors to CPU".into()));
        }
        x.validate()?;
        y.validate()?;
        if !x.is_contiguous() || !y.is_contiguous() {
            return Err(invalid(
                "input and output must use contiguous storage; materialize contiguous tensor views"
                    .into(),
            ));
        }
        // Complete binding precedes every source read and scratch write.
        let [staging] = layout.bind(workspace).map_err(|error| {
            invalid(format!(
                "{error}; admit the complete decode workspace before execution"
            ))
        })?;
        if metadata.elements() == 0 {
            return Ok(());
        }
        let staged = staging.bytes() != 0;
        {
            // SAFETY: checked contiguous byte ranges are addressable and live;
            // disjointness is proven by layout planning, or supplied by scratch.
            let src =
                unsafe { std::slice::from_raw_parts(x.data_ptr::<u8>(), metadata.packed_bytes()) };
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    if staged {
                        staging.ptr().0.cast::<MaybeUninit<u8>>()
                    } else {
                        y.data_ptr_mut::<MaybeUninit<u8>>()
                    },
                    metadata.output_bytes(),
                )
            };
            RowDecoder::new(metadata).decode(src, dst);
        }
        if staged {
            // SAFETY: decoding initialized every staging byte. Source slices
            // have ended, and executor scratch is disjoint from output storage.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staging.ptr().0.cast::<u8>(),
                    y.data_ptr_mut::<u8>(),
                    metadata.output_bytes(),
                );
            }
        }
        Ok(())
    }
}

/// Check exact contiguous byte ranges without constructing payload references.
/// Allocation bounds and lifetime remain the owning executor's responsibility.
pub(super) fn packed_output_overlaps(
    op: &str,
    packed: &TensorView,
    output: &TensorMut,
    packed_bytes: usize,
    output_bytes: usize,
) -> Result<bool> {
    let span = |name: &str,
                base: usize,
                offset: usize,
                bytes: usize|
     -> Result<std::ops::Range<usize>> {
        let start = base.checked_add(offset).ok_or_else(|| EpError::KernelFailed(format!("{op}: {name} buffer origin overflows host address space; bind a valid contiguous buffer")))?;
        let end = start.checked_add(bytes).filter(|_| bytes <= isize::MAX as usize).ok_or_else(|| EpError::KernelFailed(format!("{op}: {name} buffer extent overflows host address space; bind a smaller contiguous buffer")))?;
        Ok(start..end)
    };
    let source = span(
        "packed input",
        packed.data.0 as usize,
        packed.byte_offset,
        packed_bytes,
    )?;
    let target = span(
        "decoded output",
        output.data.0 as usize,
        output.byte_offset,
        output_bytes,
    )?;
    Ok(!source.is_empty()
        && !target.is_empty()
        && source.start < target.end
        && target.start < source.end)
}

pub(super) fn projection_format(format: Format) -> Option<BlockFormat> {
    Some(match format {
        Format::Iq4Nl => BlockFormat::Iq4Nl,
        Format::Iq4Xs => BlockFormat::Iq4Xs,
        Format::Iq2Xxs => BlockFormat::Iq2Xxs,
        Format::Iq2Xs => BlockFormat::Iq2Xs,
        Format::Iq2S => BlockFormat::Iq2S,
        Format::Iq3Xxs => BlockFormat::Iq3Xxs,
        Format::Iq3S => BlockFormat::Iq3S,
        Format::Iq1S => BlockFormat::Iq1S,
        Format::Iq1M => BlockFormat::Iq1M,
        Format::Q2K => BlockFormat::Q2K,
        Format::Q3K => BlockFormat::Q3K,
        Format::Q5K => BlockFormat::Q5K,
        Format::Q6K => BlockFormat::Q6K,
        Format::Q8_0 => BlockFormat::Q8_0,
        _ => return None,
    })
}

#[cfg(not(feature = "scalar-fallback"))]
const _: () = assert!(
    nxrt_quantization::Reconstruction::VECTORIZED,
    "packed CPU decoding needs SIMD; use nxrt-ep-cpu/scalar-fallback on portable targets"
);

pub(super) fn decoder(format: Format) -> fn(&[u8], &mut [f32]) {
    if let Some(projection) = projection_format(format) {
        return projection.decoder();
    }
    match format {
        Format::Q1_0 => decode_lanes::<41>,
        Format::Q2_0 => decode_lanes::<42>,
        Format::F8E4M3 => decode_lanes::<43>,
        Format::Q4_0 => decode_lanes::<2>,
        Format::Q4_1 => decode_lanes::<3>,
        Format::Q5_0 => decode_lanes::<6>,
        Format::Q5_1 => decode_lanes::<7>,
        Format::Q8_1 => decode_lanes::<9>,
        Format::Q4K => decode_lanes::<12>,
        Format::Q8K => decode_lanes::<15>,
        Format::Tq1_0 => decode_lanes::<34>,
        Format::Tq2_0 => decode_lanes::<35>,
        Format::Mxfp4 => decode_lanes::<39>,
        Format::Nvfp4 => decode_lanes::<40>,
        _ => unreachable!("legacy block format was resolved above"),
    }
}

mod byte_planes;

fn fp16(data: &[u8], offset: usize) -> f32 {
    half::f16::from_le_bytes([data[offset], data[offset + 1]]).to_f32()
}

// Keep the plane order and exact scale arithmetic from the packed
// specification. Each inner loop has contiguous reads and a shared scale.
fn decode_lanes<const FORMAT: u8>(b: &[u8], values: &mut [f32]) {
    const E2M1: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    match FORMAT {
        2 | 3 | 6 | 7 | 12 => {
            let format = match FORMAT {
                2 => Format::Q4_0,
                3 => Format::Q4_1,
                6 => Format::Q5_0,
                7 => Format::Q5_1,
                _ => Format::Q4K,
            };
            nxrt_quantization::dequantize_gguf_block(format, b, values)
                .expect("validated canonical GGUF block and output widths");
        }
        9 | 15 => {
            let d = if FORMAT == 9 {
                fp16(b, 0)
            } else {
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            };
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if FORMAT == 9 {
                return byte_planes::neon::q8(&b[4..4 + values.len()], d, values);
            }
            for (dst, q) in values
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(b[4..].as_chunks::<8>().0)
            {
                nxrt_quantization::Reconstruction::Scale(d).write(q.map(|x| x as i8), dst);
            }
        }
        34 => {
            let d = fp16(b, 52);
            ternary_planes::<32>(&b[..32], &mut values[..160], d);
            ternary_planes::<16>(&b[32..48], &mut values[160..240], d);
            // The last four bytes encode only four planes. Pair adjacent
            // planes so the final 16 values still use two full vectors.
            for (dst, factors) in values[240..]
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip([[1, 3], [9, 27]])
            {
                nxrt_quantization::Reconstruction::Scale(d).write(
                    std::array::from_fn(|i| trit(b[48 + i % 4], factors[i / 4])),
                    dst,
                );
            }
        }
        35 => {
            let d = fp16(b, 64);
            for (src, group) in b[..64].chunks_exact(32).zip(values.chunks_exact_mut(128)) {
                for (i, plane) in group.chunks_exact_mut(32).enumerate() {
                    for (q, dst) in src
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .zip(plane.as_chunks_mut::<8>().0)
                    {
                        nxrt_quantization::Reconstruction::Scale(d)
                            .write(q.map(|x| ((x >> (2 * i)) & 3) as i8 - 1), dst);
                    }
                }
            }
        }
        39 => {
            // GGUF MXFP4 treats 255 as a finite doubled-code scale, unlike
            // the OCP E8M0 operator where that exponent is reserved for NaN.
            let e = u32::from(b[0]);
            let d = f32::from_bits(if e < 2 {
                0x0020_0000 << e
            } else {
                (e - 1) << 23
            });
            decode_nibbles::<16>(&b[1..], values, d, &E2M1);
        }
        40 => {
            for ((&e, src), group) in b[..4]
                .iter()
                .zip(b[4..].chunks_exact(8))
                .zip(values.chunks_exact_mut(16))
            {
                let mantissa = e & 7;
                let exponent = u32::from((e >> 3) & 15);
                let d = if e == 0 || e == 127 {
                    0.
                } else if exponent == 0 {
                    f32::from(mantissa) * (1. / 1024.)
                } else {
                    f32::from_bits(((exponent + 119) << 23) | (u32::from(mantissa) << 20))
                };
                decode_nibbles::<8>(src, group, d, &E2M1);
            }
        }
        41 => {
            let d = fp16(b, 0).to_bits();
            for (group, &bits) in values.as_chunks_mut::<8>().0.iter_mut().zip(&b[2..]) {
                byte_planes::signs(bits, d, group);
            }
        }
        42 => {
            let d = fp16(b, 0);
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            byte_planes::neon::q2(&b[2..], d, values);
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            for (dst, q) in values
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(b[2..].as_chunks::<2>().0)
            {
                let bits = u16::from_le_bytes(*q);
                nxrt_quantization::Reconstruction::Scale(d).write(
                    std::array::from_fn(|i| ((bits >> (2 * i)) & 3) as i8 - 1),
                    dst,
                );
            }
        }
        43 => values[0] = E4M3[usize::from(b[0])],
        _ => unreachable!("checked packed format"),
    }
}

#[inline]
fn trit(x: u8, factor: u8) -> i8 {
    ((u16::from(x.wrapping_mul(factor)) * 3) >> 8) as i8 - 1
}

#[inline]
fn ternary_planes<const N: usize>(src: &[u8], out: &mut [f32], d: f32) {
    const {
        assert!(N.is_multiple_of(8));
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    byte_planes::neon::ternary(src, d, out);
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    for (plane, factor) in out.chunks_exact_mut(N).zip([1, 3, 9, 27, 81]) {
        for (dst, q) in plane
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<8>().0)
        {
            nxrt_quantization::Reconstruction::Scale(d).write(q.map(|x| trit(x, factor)), dst);
        }
    }
}

#[inline]
pub(super) fn decode_nibbles<const N: usize>(
    src: &[u8],
    out: &mut [f32],
    d: f32,
    table: &[i8; 16],
) {
    let (lo, hi) = out[..2 * N].split_at_mut(N);
    const {
        assert!(N.is_multiple_of(8));
    }
    let op = nxrt_quantization::Reconstruction::Scale(d);
    for ((q, l), h) in src[..N]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(lo.as_chunks_mut::<8>().0)
        .zip(hi.as_chunks_mut::<8>().0)
    {
        op.write(q.map(|x| table[usize::from(x & 15)]), l);
        op.write(q.map(|x| table[usize::from(x >> 4)]), h);
    }
}

/// Resolve the codec and storage type once per tensor or gather. FP8 has
/// one byte per block, so process a run instead of calling through a function
/// pointer and converting the destination dtype for each individual value.
pub(super) struct RowDecoder {
    width: usize,
    bytes: usize,
    dtype: DataType,
    decode: fn(&[u8], &mut [f32]),
}

impl RowDecoder {
    pub(super) fn new(metadata: &Metadata) -> Self {
        let (width, bytes) = metadata.format().block();
        Self {
            width,
            bytes,
            dtype: metadata.dtype(),
            decode: decoder(metadata.format()),
        }
    }

    pub(super) fn decode(&self, packed: &[u8], output: &mut [MaybeUninit<u8>]) {
        let mut block = [0.; 256];
        let element = self.dtype.byte_size();
        if self.width == 1 {
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            let (packed, output) = if self.dtype == DataType::BFloat16 {
                let n = byte_planes::neon::fp8_bf16(packed, output);
                (&packed[n..], &mut output[2 * n..])
            } else {
                (packed, output)
            };
            for (src, dst) in packed.chunks(256).zip(output.chunks_mut(256 * element)) {
                let values = &mut block[..src.len()];
                decode_fp8(src, values);
                write_values(self.dtype, values, dst);
            }
            return;
        }
        let values = &mut block[..self.width];
        for (src, dst) in packed
            .chunks_exact(self.bytes)
            .zip(output.chunks_exact_mut(self.width * element))
        {
            (self.decode)(src, values);
            write_values(self.dtype, values, dst);
        }
    }
}

pub(super) fn decode_fp8(src: &[u8], values: &mut [f32]) {
    let done = byte_planes::fp8(src, values);
    if done == src.len() {
        return;
    }
    let lut = &*E4M3;
    for (y, &x) in values[done..].iter_mut().zip(&src[done..]) {
        *y = lut[usize::from(x)];
    }
}

static E4M3: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| nxrt_ep_ops::block_dequant::decode_e4m3fn(i as u8))
});

pub(super) fn write_values(dtype: DataType, values: &[f32], output: &mut [MaybeUninit<u8>]) {
    fn convert<const N: usize>(
        values: &[f32],
        output: &mut [MaybeUninit<u8>],
        encode: impl Fn(f32) -> [u8; N],
    ) {
        for (&value, lane) in values.iter().zip(output.as_chunks_mut::<N>().0) {
            *lane = encode(value).map(MaybeUninit::new);
        }
    }
    match dtype {
        DataType::Float32 => {
            assert_eq!(output.len(), std::mem::size_of_val(values));
            // SAFETY: the decoded scratch is fully initialized, disjoint
            // from the equally sized byte destination, which can be unaligned.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr().cast(),
                    output.as_mut_ptr(),
                    output.len(),
                )
            }
        }
        DataType::Float64 => convert(values, output, |v| f64::from(v).to_ne_bytes()),
        DataType::Float16 | DataType::BFloat16 if output.as_ptr().cast::<u16>().is_aligned() => {
            assert_eq!(output.len(), values.len() * 2);
            let dst = output.as_mut_ptr().cast::<u16>();
            // SAFETY: checked alignment and capacity. The byte slice is exclusive
            // and disjoint from the initialized source. No destination read.
            unsafe {
                if dtype == DataType::Float16 {
                    crate::dtype::narrow_f16_slice_into_ptr(values, dst);
                } else {
                    crate::dtype::narrow_bf16_slice_into_ptr(values, dst);
                }
            }
        }
        DataType::Float16 | DataType::BFloat16 => {
            assert_eq!(output.len(), values.len() * 2);
            // Keep bulk conversion even for a byte-offset view. Stage at most
            // one superblock and copy the initialized prefix without alignment.
            let mut tmp = [0u16; 256];
            for (src, dst) in values.chunks(256).zip(output.chunks_mut(512)) {
                let tmp = &mut tmp[..src.len()];
                if dtype == DataType::Float16 {
                    crate::dtype::narrow_f16_slice_into(src, tmp);
                } else {
                    crate::dtype::narrow_bf16_slice_into(src, tmp);
                }
                // SAFETY: tmp has exactly dst.len() initialized bytes and is disjoint.
                unsafe {
                    std::ptr::copy_nonoverlapping(tmp.as_ptr().cast(), dst.as_mut_ptr(), dst.len());
                }
            }
        }
        _ => unreachable!("Metadata validated output dtype"),
    }
}

#[cfg(test)]
mod tests;
