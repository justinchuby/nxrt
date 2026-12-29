use super::*;
use half::f16;
use nxrt_ep_api::DevicePtrMut;

#[test]
fn padded_feedback_respects_host_offsets_strides_and_restore_policy() -> Result<()> {
    let shape = [2, 3];
    let src = ane::TensorSpec::new("", &shape, ane::DataType::Float16)
        .and_then(|s| s.with_row_stride(5))
        .and_then(|s| s.allocate())
        .map_err(error)?;
    let bits = [0x8000, 0x7e55, 0x0001, 0x7c00, 0xbc00, 0x3c00];
    src.write(&bits.map(f16::from_bits)).map_err(error)?;
    for stride in [3, 5] {
        for restore in [false, true] {
            let mut actual = [0x5555u16; 10];
            let mut expected = actual;
            let strides = [stride, 1];
            let mut out = TensorMut::new(
                DevicePtrMut(actual.as_mut_ptr().cast()),
                DataType::Float16,
                &shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(2);
            validate_output(&out, DataType::Float16, &shape)?;
            read_surface(&mut out, &src, restore)?;
            for (i, b) in bits.into_iter().enumerate() {
                expected[1 + (i / 3) * stride as usize + i % 3] =
                    if restore && b == f16::NEG_ONE.to_bits() {
                        f16::NAN.to_bits()
                    } else {
                        b
                    };
            }
            assert_eq!(actual, expected);
        }
    }
    Ok(())
}

#[test]
fn dense_readback_accepts_uninitialized_output_and_rejects_wrong_extent() -> Result<()> {
    use std::mem::MaybeUninit;
    let bits = [0x8000_0000, 0x7fc0_2345, 1, 0x7f80_0000];
    let src = ane::TensorData::from_slice(&bits.map(f32::from_bits), [4]).map_err(error)?;
    let mut dst = [MaybeUninit::<u32>::uninit(); 4];
    let mut out = TensorMut::new(
        DevicePtrMut(dst.as_mut_ptr().cast()),
        DataType::Float32,
        &[4],
        &[1],
        DeviceId::cpu(),
    );
    validate_output(&out, DataType::Float32, &[4])?;
    read_surface(&mut out, &src, false)?;
    // SAFETY: the successful dense read initialized all four elements.
    assert_eq!(unsafe { dst.assume_init_ref() }, &bits);

    let mut short = [0xabab_ababu32; 3];
    let mut out = TensorMut::new(
        DevicePtrMut(short.as_mut_ptr().cast()),
        DataType::Float32,
        &[3],
        &[1],
        DeviceId::cpu(),
    );
    validate_output(&out, DataType::Float32, &[3])?;
    assert!(read_surface(&mut out, &src, false).is_err());
    assert_eq!(short, [0xabab_abab; 3]);
    Ok(())
}

#[test]
fn padded_surface_roundtrip_repartitions_strided_rows() -> Result<()> {
    let buf = ane::TensorSpec::new("", &[2, 3], ane::DataType::Float16)
        .and_then(|s| s.with_row_stride(5))
        .and_then(|s| s.allocate())
        .map_err(error)?;
    let bits = [1u16, 2, 99, 3, 4, 99, 5, 6];
    let input = TensorView::new(
        nxrt_ep_api::DevicePtr(bits.as_ptr().cast()),
        DataType::Float16,
        &[3, 2],
        &[-3, 1],
        DeviceId::cpu(),
    )
    .with_byte_offset(12);
    assert!(surface_strides(&buf, DataType::Bool).is_none());
    assert!(surface_strides(&buf, DataType::Float32).is_none());
    assert!(try_write_strided(&input, &buf)?);
    let mut actual = [77u16; 9];
    let mut out = TensorMut::new(
        DevicePtrMut(actual.as_mut_ptr().cast()),
        DataType::Float16,
        &[3, 2],
        &[3, 1],
        DeviceId::cpu(),
    );
    validate_output(&out, DataType::Float16, &[3, 2])?;
    read_surface(&mut out, &buf, false)?;
    assert_eq!(actual, [5, 6, 77, 3, 4, 77, 1, 2, 77]);
    Ok(())
}

#[test]
fn gather_rejects_bad_values_without_reporting_a_device_failure() {
    for index in [-4i64, 3, i64::MAX] {
        assert!(matches!(
            checked_indices(&index.to_ne_bytes(), 3),
            Err(EpError::InvalidTensorData { reason }) if reason.contains("Gather index")
        ));
    }
    assert!(checked_indices(&(-3i64).to_ne_bytes(), 3).is_ok());
    assert!(matches!(
        checked_indices(&[0; 7], 3),
        Err(EpError::KernelFailed(_))
    ));
}
