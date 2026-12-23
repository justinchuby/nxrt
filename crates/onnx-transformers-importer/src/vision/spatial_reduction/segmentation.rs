use crate::{Roles, vision::spatial_projection};
use anyhow::{Result, ensure};
use nxrt_ir::DataType;
use nxrt_mobius::models::{
    conv_norm::{ConvActivation, ConvBatchNorm, ConvPadding},
    spatial_reduction_vision::SpatialSegmentation,
};

pub(super) fn bind(
    roles: &mut Roles<'_>,
    widths: impl ExactSizeIterator<Item = usize>,
    decoder_width: usize,
    labels: usize,
) -> Result<SpatialSegmentation> {
    let current = "decode_head.linear_projections";
    let legacy = "decode_head.linear_c";
    let has = |stem| {
        roles
            .source
            .contains_key(format!("{stem}.0.proj.weight").as_str())
    };
    let prefix = match (has(current), has(legacy)) {
        (true, false) => current,
        (false, true) => legacy,
        _ => anyhow::bail!(
            "SegFormer segmentation requires one original projection namespace, {current} or {legacy}; restore the unmixed decode head weights"
        ),
    };
    let stages = widths.len();
    let projections = widths
        .enumerate()
        .map(|(i, width)| roles.linear(&format!("{prefix}.{i}.proj"), decoder_width, width, true))
        .collect::<Result<Vec<_>>>()?;
    let bn = "decode_head.batch_norm";
    let counter = format!("{bn}.num_batches_tracked");
    if let Some(tensor) = roles.source.remove(counter.as_str()) {
        ensure!(
            tensor.dtype == DataType::Int64 && tensor.shape.is_empty(),
            "SegFormer {counter} must be the original scalar Int64 BatchNorm counter"
        );
    }
    let norm = [
        roles.take(&format!("{bn}.weight"), &[decoder_width])?,
        roles.take(&format!("{bn}.bias"), &[decoder_width])?,
        roles.take(&format!("{bn}.running_mean"), &[decoder_width])?,
        roles.take(&format!("{bn}.running_var"), &[decoder_width])?,
    ];
    let fusion = ConvBatchNorm {
        weight: roles.take(
            "decode_head.linear_fuse.weight",
            &[decoder_width, decoder_width * stages, 1, 1],
        )?,
        norm,
        stride: 1,
        groups: 1,
        padding: ConvPadding::Symmetric,
        activation: ConvActivation::Relu,
    };
    let classifier = spatial_projection(
        roles,
        "decode_head.classifier",
        [labels, decoder_width, 1, 1],
        1,
        0,
        1,
    )?;
    Ok(SpatialSegmentation {
        projections,
        decoder_width,
        fusion,
        classifier,
    })
}
