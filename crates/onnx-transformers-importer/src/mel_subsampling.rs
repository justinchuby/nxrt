use crate::Roles;
use anyhow::{Result, ensure};
use nxrt_ir::DataType;
use nxrt_mobius::{
    models::mel_subsample::{DepthwiseMelStage, DepthwiseMelSubsample},
    nn::{Activation, Linear},
};
use std::num::NonZeroUsize;

pub(crate) struct SubsamplingGeometry {
    pub(crate) mel_bins: NonZeroUsize,
    pub(crate) stride: NonZeroUsize,
    pub(crate) stages: u32,
    pub(crate) channels: usize,
    pub(crate) kernel: usize,
    pub(crate) projection: [usize; 2],
    pub(crate) activation: Activation,
    pub(crate) mask_input: bool,
}

pub(crate) fn bind_depthwise_subsampler(
    mut roles: Roles<'_>,
    geometry: SubsamplingGeometry,
    [convs, projection]: [&str; 2],
) -> Result<DepthwiseMelSubsample> {
    let dtype = roles.dtype;
    let SubsamplingGeometry {
        mel_bins,
        stride,
        stages: count,
        channels,
        kernel,
        projection: [hidden, width],
        activation,
        mask_input,
    } = geometry;
    ensure!(
        count > 0,
        "mel subsampler requires at least one convolution stage"
    );
    let mut conv = |i, shape: &[usize]| -> Result<_> {
        Ok((
            roles.take_parameter(&format!("{convs}.{i}.weight"), shape)?,
            roles.take_parameter(&format!("{convs}.{i}.bias"), &[channels])?,
        ))
    };
    let mut stages = vec![DepthwiseMelStage {
        spatial: conv(0, &[channels, 1, kernel, kernel])?,
        pointwise: None,
    }];
    for i in 0..count - 1 {
        stages.push(DepthwiseMelStage {
            spatial: conv(2 + 3 * i, &[channels, 1, kernel, kernel])?,
            pointwise: Some(conv(3 + 3 * i, &[channels, channels, 1, 1])?),
        });
    }
    let projection = Linear::new(
        roles.take_parameter(&format!("{projection}.weight"), &[hidden, width])?,
        Some(roles.take_parameter(&format!("{projection}.bias"), &[hidden])?),
        DataType::Float32,
    )?;
    ensure!(
        roles.source.is_empty(),
        "unexpected mel subsampler tensor in {:?}: {:?}; restore the original convolution and projection weights",
        roles.namespace,
        roles.source.keys().next()
    );
    Ok(DepthwiseMelSubsample {
        mel_bins,
        stride,
        stages,
        activation,
        projection,
        dtype,
        mask_input,
    })
}
