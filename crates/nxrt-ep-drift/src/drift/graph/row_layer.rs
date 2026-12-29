//! FP32 last-axis LayerNormalization for whole-graph execution.
use super::*;

pub(super) fn emit(
    builder: &mut Builder,
    x: &Value,
    scale: &Value,
    bias: Option<&Value>,
    epsilon: f32,
) -> Result<Option<Value>> {
    let [batch, height, width, channels] = x.shape();
    let Some(planes) = batch.checked_mul(height) else {
        return Ok(None);
    };
    if !crate::layer_normalization::row_affine(channels, scale.shape(), bias.map(Value::shape))
        || !builder.supports_x_workgroup(32)?
    {
        return Ok(None);
    }
    let mut ports = vec![(c"src", x), (c"gain", scale)];
    if let Some(v) = bias {
        ports.push((c"bias", v));
    }
    let source = crate::layer_normalization::row_source(
        height,
        channels,
        epsilon,
        scale.shape(),
        bias.map(Value::shape),
    );
    // SAFETY: one subgroup per row, disjoint complete float4 slices,
    // with both affine inputs checked against the row width.
    let out = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"output", Tensor::new(x.shape(), Scalar::F32)?)],
            Some([32, width as u32, planes as u32]),
            Some([32, 1, 1]),
        )
    }?;
    Ok(Some(out[0].clone()))
}

#[test]
#[ignore = "requires the native Drift Metal backend"]
fn metal_layer_rows_preserve_small_deviations_and_affine() -> anyhow::Result<()> {
    use nxrt_ir::static_shape;
    for (width, bias) in [(128, false), (132, true), (768, false), (4096, true)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let shape = [2, 3, 5, width];
        let [x, y] =
            std::array::from_fn(|_| g.create_value(DataType::Float32, static_shape(shape)));
        let gains = if width == 128 || width == 132 {
            1
        } else {
            width
        };
        let shifts = if width == 4096 { 1 } else { width };
        let scale = g.create_value(DataType::Float32, static_shape([gains]));
        let mut inputs = vec![x, scale];
        let data: Vec<f32> = (0..30 * width)
            .map(|i| match (i / width) % 3 {
                0 => 8192. + (i % 2) as f32 / 1024.,
                1 => -1.25,
                _ => ((i * 13) % 97) as f32 / 47. - 1.,
            })
            .collect();
        let gain: Vec<_> = (0..gains).map(|i| 0.3 + i as f32 / width as f32).collect();
        let shift: Vec<_> = (0..shifts)
            .map(|i| if bias { (i % 9) as f32 / 8. } else { 0. })
            .collect();
        let mut values = vec![data.as_slice(), gain.as_slice()];
        if bias {
            inputs.push(g.create_value(DataType::Float32, static_shape([shifts])));
            values.push(&shift);
        }
        g.insert_node(Node::new(
            NodeId(0),
            "LayerNormalization",
            inputs.iter().copied().map(Some).collect(),
            vec![y],
        ));
        g.set_inputs(inputs);
        g.set_outputs(vec![y]);
        let actual = run_static_metal(&g, &values)?;
        assert_eq!(actual.len(), data.len());
        for (row, out) in data.chunks_exact(width).zip(actual.chunks_exact(width)) {
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64;
            let var = row
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / width as f64;
            for (i, &v) in out.iter().enumerate() {
                let expected = (f64::from(row[i]) - mean) / (var + 1e-5).sqrt()
                    * f64::from(gain[i % gains])
                    + f64::from(shift[i % shifts]);
                assert!(
                    (f64::from(v) - expected).abs() < 2e-5,
                    "width {width}, lane {i}: {v} vs {expected}"
                );
            }
        }
    }
    Ok(())
}
