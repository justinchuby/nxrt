use super::{DOUBLE, PackedFormat, dequantize_input};
use crate::engine::{MlxError, NodeDesc, TranslationContext, mlx_dtype_from_onnx};
use crate::registry::NodeView;
use crate::sys::mlx;

pub(super) use crate::mlx::metal::{Kernel, is_gpu};
pub(super) const DECODE: &str = include_str!("../../metal/packed/decode.metal");

pub(super) fn has_decoder(node: &NodeView) -> bool {
    node.output_info(0).is_some_and(|output| {
        matches!(
            output.dtype,
            super::FLOAT | super::FLOAT16 | super::BFLOAT16
        )
    }) && PackedFormat::parse(&node.string_attr("format", "")).is_some()
}

// Original affine and K kernels have a dense, private selector used by
// repacking as well. Extended readers use the shared GGML discriminant.
pub(super) fn id(format: PackedFormat) -> i32 {
    use PackedFormat::*;
    match format {
        Q4_0 => 0,
        Q4_1 => 1,
        Q5_0 => 2,
        Q5_1 => 3,
        Q8_0 => 4,
        Q8_1 => 5,
        Q2K => 6,
        Q3K => 7,
        Q4K => 8,
        Q5K => 9,
        Q6K => 10,
        Q8K | Iq2Xxs | Iq2Xs | Iq3Xxs | Iq1S | Iq4Nl | Iq3S | Iq2S | Iq4Xs | Iq1M | Tq1_0
        | Tq2_0 | Mxfp4 | Nvfp4 | Q1_0 | Q2_0 | F8E4M3 => format as i32,
    }
}

/// Build only the selected IQ codebook. Lazy initialization keeps the dense
/// path independent of the table size and avoids regenerating source per step.
pub(super) fn header(format: PackedFormat) -> &'static str {
    use super::iq_tables::*;
    use PackedFormat::*;
    use std::sync::LazyLock;
    fn extended(values: &[i8]) -> String {
        let fp8 = crate::ops::float8::Format::E4M3Fn.metal();
        let reader = include_str!("../../metal/packed/extended.metal");
        let table = format!("{values:?}");
        format!(
            "constant char mlx_iq_table[] = {{{}}};\n{fp8}\n{reader}",
            &table[1..table.len() - 1]
        )
    }
    fn book(table: Codebook, rows: usize, width: usize) -> String {
        let values: Vec<i8> = (0..rows)
            .flat_map(|i| table.row(i).into_iter().take(width).map(|v| v as i8))
            .collect();
        extended(&values)
    }
    static PLAIN: LazyLock<String> = LazyLock::new(|| extended(&[0]));
    static IQ4: LazyLock<String> =
        LazyLock::new(|| extended(&nxrt_ir::dequantize_packed::IQ4_NL_CODEBOOK));
    static ONE: LazyLock<String> = LazyLock::new(|| book(IQ1_S, 2048, 8));
    static TWO_XXS: LazyLock<String> = LazyLock::new(|| book(IQ2_XXS, 256, 8));
    static TWO_XS: LazyLock<String> = LazyLock::new(|| book(IQ2_XS, 512, 8));
    static TWO_S: LazyLock<String> = LazyLock::new(|| book(IQ2_S, 1024, 8));
    static THREE_XXS: LazyLock<String> = LazyLock::new(|| book(IQ3_XXS, 256, 4));
    static THREE_S: LazyLock<String> = LazyLock::new(|| book(IQ3_S, 512, 4));
    match format {
        Iq1S | Iq1M => &ONE,
        Iq2Xxs => &TWO_XXS,
        Iq2Xs => &TWO_XS,
        Iq2S => &TWO_S,
        Iq3Xxs => &THREE_XXS,
        Iq3S => &THREE_S,
        Iq4Nl | Iq4Xs => &IQ4,
        Q8K | Tq1_0 | Tq2_0 | Mxfp4 | Nvfp4 | Q1_0 | Q2_0 | F8E4M3 => &PLAIN,
        _ => DECODE,
    }
}

pub(super) fn dequantize(
    ctx: &mut TranslationContext,
    node: &NodeDesc,
    format: PackedFormat,
    shape: &[i64],
) -> Result<Option<mlx::mlx_array>, MlxError> {
    let format_id = id(format);
    if node.outputs[0].otype == DOUBLE || !is_gpu(ctx)? {
        return Ok(None);
    }
    let (input, shape, count) = dequantize_input(ctx, node, format, shape)?;
    let dtype = mlx_dtype_from_onnx(node.outputs[0].otype);
    if count == 0 {
        return ctx.zeros(&shape, dtype).map(Some);
    }
    let width = count.min(65536) as i32;
    let Ok(height) = i32::try_from(count.div_ceil(width as usize)) else {
        return Ok(None);
    };
    let (block, bytes) = format.block();
    let result = Kernel {
        name: c"mlx_packed_dequantize",
        source: include_str!("../../metal/packed/dequantize.metal"),
        header: header(format),
        templates: &[
            ("FORMAT", format_id),
            ("BLOCK", block as i32),
            ("BYTES", bytes as i32),
            ("GRID_X", width),
        ],
        shape: &shape,
        dtype,
        grid: [width, height, 1],
        group: [256.min(width), 1, 1],
    }
    .run(ctx, &[("packed", input)])?;
    ctx.mark_fast("mlx_packed_dequantize");
    Ok(Some(result))
}
