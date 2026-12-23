//! Standard ONNX codec for GGML block rows whose leading extent is dynamic.
//!
//! `DequantizePacked` and the packed-output requantizers declare one static
//! logical shape. State that grows along a leading axis instead encodes each
//! trailing row independently, so appending rows never re-encodes old ones.
use super::{
    portable_body::Body,
    portable_requantize::{assert_encodable, bit_cast, encode_block, nonfinite},
};
use crate::{Attribute, DataType, Graph, ValueId, dequantize_packed::Format};
use DataType::{Float16, Float32, Int32, Int64, Uint8, Uint16};

/// A block format with an admitted row encoder and decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PackedRows {
    format: Format,
    width: usize,
}

impl PackedRows {
    /// Rows of `width` logical elements. Only Q4_1 is admitted: its block is
    /// self-contained, so row bytes are `width / 32 * 20`.
    pub fn new(format: Format, width: usize) -> Result<Self, String> {
        if format != Format::Q4_1 {
            return Err(format!(
                "packed row storage supports gguf:q4_1, not {}; select q4_1 or a floating-point storage type",
                format.name()
            ));
        }
        let (block, _) = format.block();
        if width == 0 || !width.is_multiple_of(block) {
            return Err(format!(
                "{} rows need a positive width divisible by {block}, got {width}; select a floating-point storage type for this tensor",
                format.name()
            ));
        }
        Ok(Self { format, width })
    }

    pub fn format(self) -> Format {
        self.format
    }

    /// Logical Float32 elements per row.
    pub fn width(self) -> usize {
        self.width
    }

    /// Physical bytes per encoded row.
    pub fn row_bytes(self) -> usize {
        let (block, bytes) = self.format.block();
        self.width / block * bytes
    }

    /// Encode the trailing axis of a Float32 tensor `[..., width]` into
    /// `uint8 [..., row_bytes]`, matching the GGML reference encoder. A
    /// non-finite input fails the forward instead of storing undefined codes.
    pub fn encode(self, graph: &mut Graph, source: ValueId) -> ValueId {
        let mut body = Body(graph);
        let lead = leading_shape(&mut body, source);
        let block = body.reshape(source, &[-1, self.format.block().0 as i64], Float32);
        let invalid = nonfinite(&mut body, block);
        let (encoded, invalid) = encode_block(&mut body, self.format, block, invalid)
            .expect("admitted packed row format has a block encoder");
        let encoded = assert_encodable(&mut body, encoded, invalid);
        let row = body.vector(&[self.row_bytes() as i64]);
        let shape = body.op("Concat", &[lead, row], Int64, [("axis", Attribute::Int(0))]);
        body.binary("Reshape", encoded, shape, Uint8)
    }

    /// Decode `uint8 [..., row_bytes]` into Float32 `[..., width]`.
    pub fn decode(self, graph: &mut Graph, packed: ValueId) -> ValueId {
        let mut body = Body(graph);
        let lead = leading_shape(&mut body, packed);
        let (block, bytes) = self.format.block();
        // Keep explicit extents: an empty history cannot infer a `-1` axis.
        let split = body.vector(&[(self.width / block) as i64, bytes as i64]);
        let split = body.op(
            "Concat",
            &[lead, split],
            Int64,
            [("axis", Attribute::Int(0))],
        );
        let blocks = body.binary("Reshape", packed, split, Uint8);
        let half = |body: &mut Body<'_>, start: i64| {
            let low = columns(body, blocks, start, start + 1);
            let high = columns(body, blocks, start + 1, start + 2);
            let low = body.cast(low, Int32);
            let high = body.cast(high, Int32);
            let byte = body.int32(256);
            let high = body.binary("Mul", high, byte, Int32);
            let bits = body.binary("Add", low, high, Int32);
            let bits = body.cast(bits, Uint16);
            let half = bit_cast(body, bits, Float16);
            body.cast(half, Float32)
        };
        let scale = half(&mut body, 0);
        let minimum = half(&mut body, 2);
        let codes = columns(&mut body, blocks, 4, bytes as i64);
        let mask = inline_scalar(&mut body, 0x0f);
        let low = body.binary("BitwiseAnd", codes, mask, Uint8);
        let four = inline_scalar(&mut body, 4);
        let high = body.op(
            "BitShift",
            &[codes, four],
            Uint8,
            [("direction", Attribute::String(b"RIGHT".to_vec()))],
        );
        let high = body.cast(high, Float32);
        let low = body.cast(low, Float32);
        let lanes = body.op(
            "Concat",
            &[low, high],
            Float32,
            [("axis", Attribute::Int(-1))],
        );
        let scaled = body.binary("Mul", lanes, scale, Float32);
        let decoded = body.binary("Add", scaled, minimum, Float32);
        let row = body.vector(&[self.width as i64]);
        let shape = body.op("Concat", &[lead, row], Int64, [("axis", Attribute::Int(0))]);
        body.binary("Reshape", decoded, shape, Float32)
    }
}

fn leading_shape(body: &mut Body<'_>, value: ValueId) -> ValueId {
    let shape = body.unary("Shape", value, Int64);
    let start = body.vector(&[0]);
    let end = body.vector(&[-1]);
    body.op("Slice", &[shape, start, end], Int64, [])
}

fn columns(body: &mut Body<'_>, blocks: ValueId, start: i64, end: i64) -> ValueId {
    let starts = body.vector(&[start]);
    let ends = body.vector(&[end]);
    let axes = body.vector(&[-1]);
    body.op("Slice", &[blocks, starts, ends, axes], Uint8, [])
}

fn inline_scalar(body: &mut Body<'_>, value: u8) -> ValueId {
    super::inline_constant(body.0, Uint8, vec![], vec![value])
}
