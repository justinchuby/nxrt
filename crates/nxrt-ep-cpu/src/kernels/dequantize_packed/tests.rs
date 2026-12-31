use super::*;
use crate::kernels::testutil::PreparedTestKernel;
use nxrt_ep_api::{DevicePtr, DevicePtrMut};
use nxrt_ir::{Attribute, DeviceId, NodeId};

fn kernel(format: Format, dtype: DataType, rows: usize) -> PackedKernel {
    let mut node = Node::new(NodeId(0), "DequantizePacked", vec![], vec![]);
    node.attributes.insert(
        "format".into(),
        Attribute::String(format.name().as_bytes().to_vec()),
    );
    node.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![rows as i64, format.block().0 as i64]),
    );
    node.attributes.insert(
        "output_dtype".into(),
        Attribute::Int(i64::from(dtype.to_onnx())),
    );
    PackedKernel(Metadata::from_node(&node).unwrap())
}

fn requirement(
    kernel: &PackedKernel,
    input: TensorView,
    output: &TensorMut,
    cached: WorkspacePreparation,
) -> WorkspaceRequirement {
    kernel
        .workspace_requirement_for_execution(
            &[input],
            std::slice::from_ref(output),
            &[],
            &[],
            Some(cached),
        )
        .unwrap()
        .require_ready()
        .unwrap()
}

#[test]
fn every_format_and_output_dtype_preserves_direct_and_overlapping_decode() {
    for &format in Format::ALL {
        for dtype in [
            DataType::Float32,
            DataType::Float64,
            DataType::Float16,
            DataType::BFloat16,
        ] {
            let kernel = kernel(format, dtype, 2);
            let packed: Vec<u8> = (0..kernel.0.packed_bytes())
                .map(|i| (i.wrapping_mul(37).wrapping_add(11) % 256) as u8)
                .collect();
            let source_shape = [packed.len()];
            let source = TensorView::new(
                DevicePtr(packed.as_ptr().cast()),
                DataType::Uint8,
                &source_shape,
                &[1],
                DeviceId::cpu(),
            );
            let strides = [format.block().0 as i64, 1];
            let bytes = kernel.0.output_bytes();
            let mut reference = vec![0u64; bytes.div_ceil(8)];
            let mut output = TensorMut::new(
                DevicePtrMut(reference.as_mut_ptr().cast()),
                dtype,
                kernel.0.shape(),
                &strides,
                DeviceId::cpu(),
            );
            let direct = requirement(&kernel, source, &output, WorkspacePreparation::Deferred);
            assert_eq!(direct.capacity.minimum(), 0);
            // Disjoint storage needs neither admission nor output copying.
            kernel
                .execute_in_context(
                    &[source],
                    std::slice::from_mut(&mut output),
                    nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
                )
                .unwrap();
            let reference =
                unsafe { std::slice::from_raw_parts(reference.as_ptr().cast::<u8>(), bytes) }
                    .to_vec();
            // Keep `output_offset` 8-byte aligned (32 or 40) while guaranteeing
            // genuine byte overlap in both directions even for compact formats
            // such as `F8E4M3` whose 2-row packed payload is only 2 bytes.
            let src_before_out = if packed.len() > 8 {
                32
            } else {
                40 - (packed.len() / 2).max(1)
            };
            let src_after_out = if bytes > 8 {
                40
            } else {
                32 + (bytes / 2).max(1)
            };
            for (source_offset, output_offset) in
                [(32, 32), (src_before_out, 40), (src_after_out, 32)]
            {
                let mut backing =
                    vec![0xababababababababu64; (bytes + packed.len() + 128).div_ceil(8)];
                let base = backing.as_mut_ptr().cast::<u8>();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        packed.as_ptr(),
                        base.add(source_offset),
                        packed.len(),
                    );
                }
                let source = TensorView::new(
                    DevicePtr(base.cast()),
                    DataType::Uint8,
                    &source_shape,
                    &[1],
                    DeviceId::cpu(),
                )
                .with_byte_offset(source_offset);
                let mut output = TensorMut::new(
                    DevicePtrMut(base.cast()),
                    dtype,
                    kernel.0.shape(),
                    &strides,
                    DeviceId::cpu(),
                );
                output.byte_offset = output_offset;
                // Cached disjoint Ready must never hide a changed aliasing origin.
                let req = requirement(
                    &kernel,
                    source,
                    &output,
                    WorkspacePreparation::Ready(direct),
                );
                assert_eq!(req.capacity.minimum(), bytes as u64);
                let before =
                    unsafe { std::slice::from_raw_parts(base, backing.len() * 8) }.to_vec();
                kernel
                    .execute_prepared(&[source], std::slice::from_mut(&mut output))
                    .unwrap();
                let after = unsafe { std::slice::from_raw_parts(base, backing.len() * 8) };
                assert_eq!(
                    &after[output_offset..output_offset + bytes],
                    reference,
                    "{} {dtype:?}",
                    format.name()
                );
                assert_eq!(&after[..output_offset], &before[..output_offset]);
                assert_eq!(
                    &after[output_offset + bytes..],
                    &before[output_offset + bytes..]
                );
            }
        }
    }
}

#[test]
fn q8_codes_skip_auxiliary_sums_and_keep_signed_zero() {
    for format in [Format::Q8_1, Format::Q8K] {
        let (width, bytes) = format.block();
        for scale in [-0.0f32, 0.5, -8.0] {
            let mut block = vec![0xff; bytes];
            if format == Format::Q8_1 {
                block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
            } else {
                block[..4].copy_from_slice(&scale.to_le_bytes());
            }
            for start in (0..256).step_by(width) {
                for (i, b) in block[4..4 + width].iter_mut().enumerate() {
                    *b = (i + start) as u8;
                }
                let mut out = vec![f32::NAN; width];
                decoder(format)(&block, &mut out);
                for (i, x) in out.iter().enumerate() {
                    let want = scale * f32::from((i + start) as i8);
                    assert_eq!(x.to_bits(), want.to_bits(), "{format:?} {scale} {i}");
                }
            }
        }
    }
}

#[test]
fn q8_decode_keeps_values_and_float_encoding() {
    for dtype in [
        DataType::Float32,
        DataType::Float64,
        DataType::Float16,
        DataType::BFloat16,
    ] {
        let kernel = kernel(Format::Q8_0, dtype, 1);
        let mut packed = [0u8; 34];
        packed[..2].copy_from_slice(&half::f16::from_f32(0.5).to_ne_bytes());
        for (i, byte) in packed[2..].iter_mut().enumerate() {
            *byte = (i as i8 - 16) as u8;
        }
        let source = TensorView::new(
            DevicePtr(packed.as_ptr().cast()),
            DataType::Uint8,
            &[34],
            &[1],
            DeviceId::cpu(),
        );
        let mut output = [0u64; 32];
        let mut view = TensorMut::new(
            DevicePtrMut(output.as_mut_ptr().cast()),
            dtype,
            &[1, 32],
            &[32, 1],
            DeviceId::cpu(),
        );
        kernel
            .execute_in_context(
                &[source],
                std::slice::from_mut(&mut view),
                nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
            )
            .unwrap();
        let bytes = unsafe {
            std::slice::from_raw_parts(output.as_ptr().cast::<u8>(), kernel.0.output_bytes())
        };
        for (i, lane) in bytes.chunks_exact(dtype.byte_size()).enumerate() {
            let expected = (i as f32 - 16.) * 0.5;
            let actual = match dtype {
                DataType::Float32 => f32::from_ne_bytes(lane.try_into().unwrap()) as f64,
                DataType::Float64 => f64::from_ne_bytes(lane.try_into().unwrap()),
                DataType::Float16 => {
                    f64::from(half::f16::from_ne_bytes(lane.try_into().unwrap()).to_f32())
                }
                DataType::BFloat16 => {
                    f64::from(half::bf16::from_ne_bytes(lane.try_into().unwrap()).to_f32())
                }
                _ => unreachable!(),
            };
            assert_eq!(actual, f64::from(expected));
        }
    }
}

#[test]
fn short_overlap_workspace_refuses_before_any_payload_or_scratch_write() {
    let kernel = kernel(Format::Q8_0, DataType::Float32, 1);
    let source = TensorView::new(
        DevicePtr(0x1000usize as *const _),
        DataType::Uint8,
        &[34],
        &[1],
        DeviceId::cpu(),
    );
    let output = TensorMut::new(
        DevicePtrMut(0x1000usize as *mut _),
        DataType::Float32,
        &[1, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    let mut scratch = [0xababababababababu64; 16];
    let req = requirement(&kernel, source, &output, WorkspacePreparation::Deferred);
    let short = WorkspaceView::new(
        DevicePtrMut(scratch.as_mut_ptr().cast()),
        req.capacity.minimum() as usize - 1,
    );
    let error = kernel
        .execute_in_context(
            &[source],
            &mut [output],
            nxrt_ep_api::resources::KernelExecutionContext::new(Some(short), None),
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("DequantizePacked") && error.to_string().contains("workspace"),
        "{error}"
    );
    assert_eq!(scratch, [0xabababababababab; 16]);
}

#[test]
fn empty_decode_validates_descriptors_and_address_overflow_fails_closed() {
    let empty = kernel(Format::Q8_0, DataType::Float32, 0);
    let ptr = std::ptr::NonNull::<u64>::dangling().as_ptr();
    let source = TensorView::new(
        DevicePtr(ptr.cast()),
        DataType::Uint8,
        &[0],
        &[1],
        DeviceId::cpu(),
    );
    let mut output = TensorMut::new(
        DevicePtrMut(ptr.cast()),
        DataType::Float32,
        &[0, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    empty
        .execute_in_context(
            &[source],
            std::slice::from_mut(&mut output),
            nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
    output.strides = &[1];
    assert!(
        empty
            .execute_in_context(
                &[source],
                std::slice::from_mut(&mut output),
                nxrt_ep_api::resources::KernelExecutionContext::new(None, None)
            )
            .is_err()
    );
    let kernel = kernel(Format::Q8_0, DataType::Float32, 1);
    let source = TensorView::new(
        DevicePtr((usize::MAX - 7) as *const _),
        DataType::Uint8,
        &[34],
        &[1],
        DeviceId::cpu(),
    );
    let mut output = [0f32; 32];
    let output = TensorMut::new(
        DevicePtrMut(output.as_mut_ptr().cast()),
        DataType::Float32,
        &[1, 32],
        &[32, 1],
        DeviceId::cpu(),
    );
    let error = kernel
        .workspace_requirement_for_execution(&[source], &[output], &[], &[], None)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("packed input buffer extent overflows"),
        "{error}"
    );
}

#[test]
#[ignore = "release throughput probe for all opset-29 packed formats"]
fn packed_decode_throughput() {
    const ELEMENTS: usize = 1 << 18;
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for &format in Format::ALL {
            let width = format.block().0;
            let kernel = kernel(format, dtype, ELEMENTS / width);
            let packed: Vec<_> = (0..kernel.0.packed_bytes())
                .map(|i| (i * 37 + i / 251 + 11) as u8)
                .collect();
            let shape = [packed.len()];
            let src = TensorView::new(
                DevicePtr(packed.as_ptr().cast()),
                DataType::Uint8,
                &shape,
                &[1],
                DeviceId::cpu(),
            );
            let mut result = vec![0u32; ELEMENTS * dtype.byte_size() / 4];
            let strides = [width as i64, 1];
            let mut dst = TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                dtype,
                kernel.0.shape(),
                &strides,
                DeviceId::cpu(),
            );
            let mut run = || {
                kernel
                    .execute_in_context(
                        &[src],
                        std::slice::from_mut(&mut dst),
                        nxrt_ep_api::resources::KernelExecutionContext::new(None, None),
                    )
                    .unwrap()
            };
            run();
            let mut ns = [0u128; 9];
            for t in &mut ns {
                let start = std::time::Instant::now();
                for _ in 0..8 {
                    run();
                }
                *t = start.elapsed().as_nanos();
            }
            ns.sort_unstable();
            eprintln!(
                "packed {dtype:?} {} {:.3} ns/value",
                format.name(),
                ns[4] as f64 / (8 * ELEMENTS) as f64
            );
            std::hint::black_box(result);
        }
    }
}

#[test]
fn packed_planes_preserve_wire_order_and_extreme_scales() {
    let mut values = [0.; 256];
    for format in [Format::Q1_0, Format::Q2_0, Format::Tq1_0, Format::Tq2_0] {
        let (width, bytes) = format.block();
        let mut b: Vec<u8> = (0..bytes).map(|i| (i * 113 + 23) as u8).collect();
        let start = if matches!(format, Format::Tq1_0 | Format::Tq2_0) {
            bytes - 2
        } else {
            0
        };
        b[start..start + 2].copy_from_slice(&half::f16::from_f32(-0.5).to_le_bytes());
        decoder(format)(&b, &mut values[..width]);
        for (j, value) in values[..width].iter().enumerate() {
            let q = match format {
                Format::Q1_0 => 2 * ((b[2 + j / 8] >> (j % 8)) & 1),
                Format::Q2_0 => (b[2 + j / 4] >> (2 * (j % 4))) & 3,
                Format::Tq2_0 => (b[32 * (j / 128) + j % 32] >> (2 * ((j / 32) % 4))) & 3,
                Format::Tq1_0 => {
                    let (offset, stride, lane) = match j {
                        0..160 => (0, 32, j),
                        160..240 => (32, 16, j - 160),
                        _ => (48, 4, j - 240),
                    };
                    let x = u32::from(b[offset + lane % stride]) * 3u32.pow((lane / stride) as u32);
                    ((x % 256) * 3 / 256) as u8
                }
                _ => unreachable!(),
            };
            assert_eq!(
                value.to_bits(),
                (-0.5 * (f32::from(q) - 1.)).to_bits(),
                "{format:?} at {j}"
            );
        }
    }
    let mut mx = [0x91; 17];
    mx[0] = 255;
    decoder(Format::Mxfp4)(&mx, &mut values[..32]);
    assert_eq!(values[..16], [f32::from_bits(254 << 23); 16]);
    assert_eq!(values[16..32], [-f32::from_bits(254 << 23); 16]);
    let mut nv = [0x91; 36];
    nv[..4].copy_from_slice(&[0, 1, 56, 127]);
    decoder(Format::Nvfp4)(&nv, &mut values[..64]);
    for (group, d) in values[..64].chunks_exact(16).zip([0., 1. / 1024., 0.5, 0.]) {
        assert_eq!(group[..8], [d; 8]);
        assert_eq!(group[8..], [-d; 8]);
    }
}

#[test]
fn packed_fp8_table_and_partial_chunk_preserve_all_encodings() {
    let packed: Vec<u8> = (0..269).map(|i| i as u8).collect();
    let kernel = kernel(Format::F8E4M3, DataType::Float32, packed.len());
    let mut dst = vec![MaybeUninit::new(0x55); 4 * packed.len() + 1];
    RowDecoder::new(&kernel.0).decode(&packed, &mut dst[1..]);
    for (&x, lane) in packed.iter().zip(dst[1..].as_chunks::<4>().0) {
        // SAFETY: every byte was initialized before the decode.
        let bits = lane.map(|v| unsafe { v.assume_init() });
        assert_eq!(
            bits,
            nxrt_ep_ops::block_dequant::decode_e4m3fn(x).to_ne_bytes()
        );
    }
}

#[test]
fn narrow_packed_writes_match_scalar_bits_at_both_byte_alignments() {
    let mut values = vec![
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(0xff80_0001),
        f32::from_bits(1),
        f32::from_bits(0x3f80_8000),
        f32::from_bits(0x3f81_8000),
        f32::from_bits(0x3f80_1000),
        f32::from_bits(0x3f80_3000),
        65504.,
        65520.,
        2f32.powi(-25),
        2f32.powi(-24),
    ];
    values.extend((0..242u32).map(|i| f32::from_bits(i.wrapping_mul(0x9e37_79b9))));
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let expected: Vec<_> = values
            .iter()
            .flat_map(|&v| match dtype {
                DataType::Float16 => half::f16::from_f32(v).to_ne_bytes(),
                _ => half::bf16::from_f32(v).to_ne_bytes(),
            })
            .collect();
        for start in [0, 1] {
            let mut bytes = vec![MaybeUninit::new(0xabu8); expected.len() + 2];
            write_values(dtype, &values, &mut bytes[start..start + expected.len()]);
            // SAFETY: initialized sentinel bytes, and every written lane is initialized.
            let bytes: Vec<_> = bytes
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            assert_eq!(bytes[start..start + expected.len()], expected);
            assert_eq!(bytes[bytes.len() - 1], 0xab);
            if start == 1 {
                assert_eq!(bytes[0], 0xab);
            }
        }
    }
}

#[cfg(all(debug_assertions, not(feature = "scalar-fallback")))]
#[test]
fn packed_every_format_reconstructs_full_rows_with_simd() {
    use nxrt_quantization::dequantize_packed_conformance::take_vector_lanes;
    for &format in Format::ALL {
        let (width, bytes) = format.block();
        let packed = vec![0x35; bytes * (256 / width)];
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let kernel = kernel(format, dtype, 256 / width);
            let mut output = vec![MaybeUninit::uninit(); 256 * dtype.byte_size()];
            take_vector_lanes();
            RowDecoder::new(&kernel.0).decode(&packed, &mut output);
            assert_eq!(
                take_vector_lanes(),
                256,
                "{format:?} {dtype:?} missed SIMD reconstruction"
            );
        }
    }
}

#[test]
fn packed_signs_preserve_every_bit_including_nan_and_negative_zero() {
    for d in [0, 0x80000000, 0x7fc01234, 0xffc01234, 0x3f800000] {
        for b in 0..=u8::MAX {
            let mut out = [0.; 8];
            byte_planes::signs(b, d, &mut out);
            for (j, v) in out.iter().enumerate() {
                assert_eq!(v.to_bits(), d ^ (u32::from((!b >> j) & 1) << 31));
            }
        }
    }
}

#[test]
fn packed_fp8_to_bf16_preserves_every_code_and_unaligned_tail() {
    for tail in 0..16 {
        let packed: Vec<_> = (0..256 + tail).map(|i| i as u8).collect();
        let kernel = kernel(Format::F8E4M3, DataType::BFloat16, packed.len());
        let mut dst = vec![MaybeUninit::new(0x55); 2 * packed.len() + 2];
        RowDecoder::new(&kernel.0).decode(&packed, &mut dst[1..1 + 2 * packed.len()]);
        // SAFETY: all bytes, including both canaries, were initialized above.
        let bytes: Vec<_> = dst
            .into_iter()
            .map(|v| unsafe { v.assume_init() })
            .collect();
        assert_eq!((bytes[0], bytes[bytes.len() - 1]), (0x55, 0x55));
        for (&x, actual) in packed.iter().zip(bytes[1..].as_chunks::<2>().0) {
            let f = nxrt_ep_ops::block_dequant::decode_e4m3fn(x);
            assert_eq!(*actual, half::bf16::from_f32(f).to_ne_bytes(), "code {x}");
        }
    }
}

#[test]
fn packed_q2_and_ternary_cover_every_input_byte() {
    for x in 0..=u8::MAX {
        let mut q = [x; 18];
        q[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
        let mut out = [0.; 256];
        decoder(Format::Q2_0)(&q, &mut out[..64]);
        for (i, &value) in out[..64].iter().enumerate() {
            assert_eq!(value, f32::from((x >> (2 * (i % 4))) & 3) - 1.);
        }
        let mut t = [x; 54];
        t[52..].copy_from_slice(&half::f16::ONE.to_le_bytes());
        decoder(Format::Tq1_0)(&t, &mut out);
        for (i, &value) in out.iter().enumerate() {
            let plane = match i {
                0..160 => i / 32,
                160..240 => (i - 160) / 16,
                _ => (i - 240) / 4,
            };
            let trit = (((u32::from(x) * 3u32.pow(plane as u32)) % 256) * 3 / 256) as i32 - 1;
            assert_eq!(value, trit as f32, "TQ1_0 byte {x} lane {i}");
        }
    }
}
