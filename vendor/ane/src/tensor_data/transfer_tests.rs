use super::{TensorDataError, TensorSpec};
use crate::{DataType, IOSurfaceExt};
use std::mem::MaybeUninit;

#[test]
fn logical_runs_match_scalar_addresses_and_leave_padding_untouched() {
    for dtype in [DataType::Float16, DataType::Float32, DataType::UInt8] {
        let w = dtype.byte_width();
        for (shape, strides, runs) in [
            ([2, 2, 2, 3], [12, 6, 3, 1], 1),
            ([2, 2, 2, 3], [17, 6, 3, 1], 2),
            ([2, 2, 2, 3], [22, 9, 3, 1], 4),
            ([2, 2, 2, 3], [30, 12, 5, 1], 8),
            ([2, 1, 2, 3], [6, 99, 3, 1], 1),
            ([2, 2, 1, 1], [8, 3, 42, 1], 4),
        ] {
            let spec = TensorSpec::new("", &shape, dtype)
                .unwrap()
                .with_layout(strides.map(|s| s * w), 64 * w)
                .unwrap();
            let mut visited = 0;
            spec.for_each_run(|_, _, _| visited += 1);
            assert_eq!(visited, runs);
            assert_eq!(spec.is_contiguous(), runs == 1);
            let tensor = spec.allocate().unwrap();
            let mut physical = vec![0xa5; spec.allocation_size()];
            // SAFETY: the fixture owns the surface exclusively throughout.
            unsafe { tensor.surface().write_bytes(&physical) }.unwrap();
            let payload = (0..spec.element_count() * w)
                .map(|i| i as u8)
                .collect::<Vec<_>>();
            tensor.write_bytes(&payload).unwrap();
            // A round trip alone could mask a shared addressing error.
            let mut expected = physical.clone();
            for (i, element) in payload.chunks_exact(w).enumerate() {
                let offset = spec.byte_offset(i).unwrap();
                expected[offset..offset + w].copy_from_slice(element);
            }
            // SAFETY: no outstanding users and every byte was initialized above.
            unsafe { tensor.surface().read_bytes(&mut physical) }.unwrap();
            assert_eq!(physical, expected);
            let mut dst = vec![MaybeUninit::uninit(); payload.len()];
            assert_eq!(tensor.read_bytes_into(&mut dst).unwrap(), payload);
            assert_eq!(&*tensor.read_bytes().unwrap(), payload);
            let values: Vec<i64> = (0..spec.element_count()).map(|i| i as i64 - 7).collect();
            if dtype == DataType::Float32 {
                assert!(tensor.write_f32_from(&values[1..], |&x| x as f32).is_err());
                tensor.write_f32_from(&values, |&x| x as f32).unwrap();
                for (i, &x) in values.iter().enumerate() {
                    let offset = spec.byte_offset(i).unwrap();
                    expected[offset..offset + w].copy_from_slice(&(x as f32).to_ne_bytes());
                }
                // SAFETY: the fixture retains exclusive access to all initialized bytes.
                unsafe { tensor.surface().read_bytes(&mut physical) }.unwrap();
                assert_eq!(physical, expected);
            } else {
                assert!(tensor.write_f32_from(&values, |&x| x as f32).is_err());
            }
        }
    }
}

#[test]
fn size_and_lease_errors_precede_copy() {
    let tensor = TensorSpec::new("", &[2], DataType::Float32)
        .unwrap()
        .allocate()
        .unwrap();
    tensor.write(&[1f32, 2.]).unwrap();
    let mut dst = [MaybeUninit::new(0xabu8); 9];
    for n in [0, 7, 9] {
        assert!(matches!(
            tensor.read_bytes_into(&mut dst[..n]),
            Err(TensorDataError::ByteLengthMismatch { expected: 8, .. })
        ));
        assert!(tensor.write_bytes(&[0; 9][..n]).is_err());
    }
    let writer = tensor.as_f32_slice_mut().unwrap();
    assert!(tensor.read_bytes_into(&mut dst[..8]).is_err());
    drop(writer);
    // SAFETY: the fixture initialized every byte, even on failure.
    assert_eq!(unsafe { dst.assume_init_ref() }, &[0xab; 9]);
    assert_eq!(&*tensor.read_f32().unwrap(), &[1., 2.]);
}

/// Compare the two public readback paths on the same completed device
/// output. No time threshold. Alternate order to balance cache effects.
#[test]
#[ignore = "requires Apple Neural Engine, run alone in release mode"]
fn completed_fp16_readback() -> Result<(), Box<dyn std::error::Error>> {
    use crate::{CompilationDescriptor, Graph};
    use half::f16;
    use std::{hint::black_box, time::Instant};

    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/onnx-genai-hostlock-darwin.flock")?;
    lock.lock()?;
    let graph = Graph::new();
    let x = graph.placeholder([1, 128, 1, 1024], DataType::Float16)?;
    let y = graph.relu(&x)?;
    let descriptor = CompilationDescriptor {
        output_types: Some(vec![DataType::Float16]),
        ..Default::default()
    };
    let program = graph.compile(&[y], &[], Some(&descriptor))?;
    let input = program.input(x)?.allocate()?;
    let output = program.output(y)?.allocate()?;
    let count = input.spec().element_count();
    let mut data = (0..count)
        .map(|i| f16::from_f32((i % 19) as f32 - 9.))
        .collect::<Vec<_>>();
    let mut reference = data.iter().map(|v| v.max(f16::ZERO)).collect::<Vec<_>>();
    let mut dst = vec![MaybeUninit::uninit(); count * 2];
    let mut times = [const { Vec::new() }; 4];
    for step in 0..110 {
        data[0] = f16::from_f32(step as f32 + 1.);
        reference[0] = data[0];
        input.write(&data)?;
        let expected = bytemuck::cast_slice::<_, u8>(&reference);
        let start = Instant::now();
        let request = program.run_async(&[&input], Some(&[&output]), None)?;
        let submitted = Instant::now();
        let results = request.wait()?;
        let ready = Instant::now();
        if step >= 10 {
            times[0].push(submitted - start);
            times[1].push(ready - submitted);
        }
        for j in 0..2 {
            let mode = (step + j) % 2;
            dst.fill(MaybeUninit::new(0xff));
            let start = Instant::now();
            let bytes = if mode == 0 {
                results[0].read_bytes_into(&mut dst)?
            } else {
                let tmp = black_box(results[0].read_bytes()?);
                dst.write_copy_of_slice(&tmp)
            };
            let elapsed = start.elapsed();
            assert_eq!(bytes.len(), expected.len());
            assert!(
                bytes == expected,
                "incorrect readback at step {step}, mode {mode}"
            );
            if step >= 10 {
                times[mode + 2].push(elapsed);
            }
        }
    }
    println!(
        "payload={} surface={} contiguous={}",
        dst.len(),
        output.allocation_size(),
        output.spec().is_contiguous()
    );
    for (label, mut samples) in ["submit", "wait", "direct", "staged"]
        .into_iter()
        .zip(times)
    {
        samples.sort_unstable();
        println!(
            "{label} n={} p50={:?} p95={:?}",
            samples.len(),
            samples[49],
            samples[94]
        );
    }
    Ok(())
}
