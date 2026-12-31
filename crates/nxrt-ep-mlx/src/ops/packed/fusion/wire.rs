//! Reconstruct dense view permutations from dimensions and axis order.
//! External ONNX never supplies a raw stride, offset or routing certificate.
use super::*;
use crate::engine::OutRef;

struct Layout {
    format: PackedFormat,
    shape: Vec<i32>,
    permutations: Vec<Permutation>,
}

fn dimensions(values: &[i64]) -> Option<Vec<i32>> {
    let shape = values
        .iter()
        .map(|&d| i32::try_from(d).ok().filter(|&d| d >= 0))
        .collect::<Option<Vec<_>>>()?;
    strides(&shape)?;
    Some(shape)
}

fn layout(
    op: &str,
    format: &str,
    bank: &[i64],
    logical: &[i64],
    mut views: &[i64],
) -> Option<Layout> {
    let format = PackedFormat::parse(format).ok()?;
    format.gpu_id()?;
    let base = dimensions(bank)?;
    if *base.last()? % format.geometry().0 as i32 != 0 {
        return None;
    }
    if logical.iter().any(|&d| d < 0) {
        return None;
    }
    let shape = reshape(&base, logical, true)?;
    strides(&shape)?;
    match op {
        "Conv" if (3..=5).contains(&shape.len()) && shape[2..].iter().all(|&d| d == 1) => {}
        "GroupedMatMul" if shape.len() == 3 => {}
        "MatMul" | "Gemm" | "Gather" if shape.len() == 2 => {}
        _ => return None,
    }
    let mut permutations = Vec::new();
    while let Some((&rank, rest)) = views.split_first() {
        let rank = usize::try_from(rank).ok()?;
        let (dims, rest) = rest.split_at_checked(rank)?;
        let (axes, rest) = rest.split_at_checked(rank)?;
        views = rest;
        if dims.iter().any(|&d| d < 0) {
            return None;
        }
        let source = reshape(&base, dims, true)?;
        let row_major = strides(&source)?;
        let mut seen = vec![false; rank];
        let mut dimensions = Vec::with_capacity(rank);
        let mut source_strides = Vec::with_capacity(rank);
        for &axis in axes {
            let i = usize::try_from(axis).ok()?;
            if std::mem::replace(seen.get_mut(i)?, true) {
                return None;
            }
            dimensions.push(source[i]);
            source_strides.push(row_major[i]);
        }
        strides(&dimensions)?;
        permutations.push(Permutation {
            dimensions,
            source_strides,
            axes: axes.to_vec(),
        });
    }
    Some(Layout {
        format,
        shape,
        permutations,
    })
}

pub(in crate::ops) fn valid_wire(
    op: &str,
    format: &str,
    bank: &[i64],
    logical: &[i64],
    views: &[i64],
) -> bool {
    layout(op, format, bank, logical, views).is_some()
}

impl FusedWeight {
    pub(in crate::ops) fn encode(&self, call: &mut NodeDesc, slot: usize) {
        call.inputs[slot] = self.decode.inputs[0].clone();
        call.strings
            .insert("bank_format".into(), self.decode.strings["format"].clone());
        call.int_arrays
            .insert("bank_shape".into(), self.decode.int_arrays["shape"].clone());
        call.int_arrays.insert(
            "weight_shape".into(),
            self.shape.iter().copied().map(i64::from).collect(),
        );
        let mut views = Vec::new();
        for perm in &self.permutations {
            let mut source = vec![0; perm.axes.len()];
            for (&axis, &dim) in perm.axes.iter().zip(&perm.dimensions) {
                source[axis as usize] = i64::from(dim);
            }
            views.push(source.len() as i64);
            views.extend(source);
            views.extend_from_slice(&perm.axes);
        }
        if !views.is_empty() {
            call.int_arrays.insert("weight_views".into(), views);
        }
    }

    pub(in crate::ops) fn from_call(
        call: &NodeDesc,
        op: &str,
        slot: usize,
        local: Option<&Self>,
    ) -> Option<Self> {
        let bank = call.int_arrays.get("bank_shape")?;
        let logical = call.int_arrays.get("weight_shape")?;
        let format = call.strings.get("bank_format")?;
        let views = call
            .int_arrays
            .get("weight_views")
            .map_or(&[][..], Vec::as_slice);
        let layout = layout(op, format, bank, logical, views)?;
        let mut decode = NodeDesc::new(
            "DequantizePacked".into(),
            String::new(),
            29,
            call.compile_shape_safety,
        );
        decode.inputs.push(call.inputs.get(slot)?.clone());
        decode.strings.insert("format".into(), format.clone());
        decode.int_arrays.insert("shape".into(), bank.clone());
        // The local output name connects the lazy producer scheduler only.
        decode.outputs.push(OutRef {
            name: local.map_or_else(String::new, |v| v.decode.outputs[0].name.clone()),
            external: false,
            ctx_index: 0,
            otype: call.outputs[0].otype,
        });
        Some(Self {
            decode,
            format: layout.format,
            shape: layout.shape,
            permutations: layout.permutations,
            device_routes: local.and_then(|v| v.device_routes.clone()),
        })
    }
}

#[test]
fn views_validate_every_axis_and_preserve_extent() {
    let valid = |views: &[i64]| valid_wire("MatMul", "gguf:q8_0", &[2, 32], &[32, 2], views);
    assert!(valid(&[2, 2, 32, 1, 0]));
    for bad in [
        &[2, 2, 32, 0, 0][..],
        &[2, 2, 31, 1, 0],
        &[2, 2, 32, 1],
        &[2, -1, 32, 1, 2],
        &[-1],
        &[i64::MAX],
    ] {
        assert!(!valid(bad), "{bad:?}");
    }
}
