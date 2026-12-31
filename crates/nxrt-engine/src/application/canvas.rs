//! Validate fixed workflow geometry separately from the source image.
use anyhow::{Result, ensure};
use nxrt_ir::DataType::Uint8;
use nxrt_metadata::{
    TensorDimension::{Any, Fixed},
    application::Port,
};
use nxrt_preprocess::image::{CanvasPolicy, MAX_IMAGE_PIXELS};
use nxrt_session::Tensor;

pub(super) fn source(canvas: &Port) -> Result<Port> {
    ensure!(
        canvas.dtype == "uint8"
            && matches!(&canvas.shape[..],
        [Fixed(1),Fixed(h),Fixed(w),Fixed(3)] if *h>0 && *w>0 && h.saturating_mul(*w)<=MAX_IMAGE_PIXELS as i64),
        "declare a fixed uint8 [1,height,width,3] RGB canvas of 1..={MAX_IMAGE_PIXELS} pixels, got {canvas:?}"
    );
    Ok(Port {
        dtype: "uint8".into(),
        shape: vec![Fixed(1), Any, Any, Fixed(3)],
    })
}

pub(super) fn apply(policy: Option<CanvasPolicy>, target: &Port, input: &Tensor) -> Result<Tensor> {
    let Some(policy) = policy else {
        return Ok(input.clone());
    };
    let [Fixed(1), Fixed(height), Fixed(width), Fixed(3)] = target.shape[..] else {
        anyhow::bail!("check RGB canvas dimensions {:?}", target.shape)
    };
    let [1, h, w, 3] = input.shape[..] else {
        anyhow::bail!(
            "provide oriented sRGB8 [1,height,width,3], got {:?}",
            input.shape
        )
    };
    ensure!(
        input.dtype == Uint8,
        "supply packed uint8 sRGB pixels, got {:?}",
        input.dtype
    );
    let pixels = policy.apply(
        input.try_as_host_bytes()?,
        [w.try_into()?, h.try_into()?],
        [width.try_into()?, height.try_into()?],
    )?;
    Ok(Tensor::from_raw(
        Uint8,
        vec![1, height as usize, width as usize, 3],
        &pixels,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aligns_packed_pixels_and_rejects_invalid_geometry() -> Result<()> {
        let pixels = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let pad = CanvasPolicy::Letterbox {
            pad_rgb: [10, 11, 12],
        };
        let output = pad.apply(&pixels, [3, 1], [3, 3])?;
        assert_eq!(&output[9..18], &pixels);
        assert_eq!(&output[..9], &[10, 11, 12].repeat(3));
        assert_eq!(
            CanvasPolicy::CenterCrop.apply(&pixels, [1, 3], [1, 1])?,
            [4, 5, 6]
        );
        assert!(pad.apply(&pixels, [2, 1], [1, 1]).is_err());
        assert!(pad.apply(&pixels, [0, 3], [1, 1]).is_err());
        assert!(
            source(&Port {
                dtype: "uint8".into(),
                shape: vec![Fixed(1), Any, Fixed(3), Fixed(3)]
            })
            .is_err()
        );
        Ok(())
    }
}
