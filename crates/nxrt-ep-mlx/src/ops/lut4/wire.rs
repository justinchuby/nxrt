//! Lookup4MatMul v1. Packed bytes hold high nibble first. The last block
//! may include padding. Decode and round before applying the transpose.
use super::*;
use crate::registry::{ClaimResult, OpDomain, OpRegistration, OpRegistry, SemanticState};

pub(super) const DOMAIN: &str = "pkg.nxrt._private.mlx";
const OP: &str = "Lookup4MatMul";
const EAGER: &str = "Lookup4MatMul checks live dimensions and selects a Metal kernel";

pub(crate) fn register(registry: &mut OpRegistry) {
    registry.register_eager(
        OpRegistration {
            semantic_state: SemanticState::Stateless,
            domain: OpDomain::Exact(DOMAIN, 1),
            op_type: OP,
            handler: execute,
            claim,
        },
        EAGER,
    );
}

impl LookupMatMul {
    pub(super) fn lower(self, node: &mut NodeDesc) {
        let mut call = NodeDesc::new(
            OP.into(),
            DOMAIN.into(),
            1,
            CompileShapeSafety::EagerOnly { reason: EAGER },
        );
        call.name = std::mem::take(&mut node.name);
        call.node_id = node.node_id;
        call.inputs = vec![node.inputs[0].clone(), self.packed, self.scales];
        call.outputs = std::mem::take(&mut node.outputs);
        call.ints.insert("rows".into(), self.rows.into());
        call.ints.insert("cols".into(), self.cols.into());
        call.ints.insert("block_size".into(), self.block.into());
        call.ints.insert("transB".into(), self.transpose.into());
        call.ints.insert("round_to".into(), self.rounding);
        // Preserve NaN payloads and signed zeros without a float text conversion.
        call.int_arrays.insert(
            "codebook_bits".into(),
            self.book.map(|v| i64::from(v.to_bits())).to_vec(),
        );
        #[cfg(feature = "fusion-ablation")]
        {
            call.lookup_rewrite = true;
        }
        *node = call;
    }
}

struct Schema {
    rows: i32,
    cols: i32,
    block: i32,
    transpose: bool,
    rounding: i64,
    book: [f32; 16],
}

impl Schema {
    fn parse(
        attr: impl Fn(&str) -> i64,
        codes: &[i64],
        dtype: ort::ONNXTensorElementDataType,
    ) -> Option<Self> {
        let rows = i32::try_from(attr("rows")).ok()?;
        let cols = i32::try_from(attr("cols")).ok()?;
        let block = i32::try_from(attr("block_size")).ok()?;
        let transpose = match attr("transB") {
            0 => false,
            1 => true,
            _ => return None,
        };
        let rounding = attr("round_to");
        if rows <= 0
            || cols <= 0
            || block <= 0
            || block % 2 != 0
            || codes.len() != 16
            || !matches!(dtype, FLOAT | HALF | BF16)
            || !matches!(rounding, t if t == 0 || t == i64::from(HALF) || t == i64::from(BF16))
            || (dtype != FLOAT && rounding != i64::from(dtype))
        {
            return None;
        }
        rows.checked_mul(cols)?;
        let n = if transpose { rows } else { cols };
        (n / 16 + i32::from(n % 16 != 0)).checked_mul(128)?;
        let mut book = [0.; 16];
        for (v, &bits) in book.iter_mut().zip(codes) {
            *v = f32::from_bits(u32::try_from(bits).ok()?);
        }
        Some(Self {
            rows,
            cols,
            block,
            transpose,
            rounding,
            book,
        })
    }

    fn extents(&self) -> (i64, i64) {
        let size = i64::from(self.rows) * i64::from(self.cols);
        let block = i64::from(self.block);
        let blocks = (size + block - 1) / block;
        (blocks * block / 2, blocks)
    }
}

fn claim(node: &NodeView) -> ClaimResult {
    crate::require!(
        node.num_inputs() == 3 && node.num_outputs() == 1 && node.num_attributes() == Some(6),
        "Lookup4MatMul v1 requires X, packed, scales, one output and six attributes"
    );
    let (Some(x), Some(p), Some(s), Some(y)) = (
        node.input_info(0),
        node.input_info(1),
        node.input_info(2),
        node.output_info(0),
    ) else {
        crate::deny!("Lookup4MatMul requires typed input and output metadata");
    };
    let (_, bits) = node.ints_attr("codebook_bits");
    let Some(spec) = Schema::parse(|k| node.int_attr(k, -1), &bits, y.dtype) else {
        crate::deny!(
            "Lookup4MatMul requires positive rows/cols, even block_size, transB 0/1, compatible round_to and sixteen FP32 codebook_bits"
        );
    };
    let (bytes, blocks) = spec.extents();
    crate::require!(
        p.dtype == UINT8
            && s.dtype == FLOAT
            && p.shape == [bytes]
            && s.shape == [blocks]
            && node.is_constant_initializer(1)
            && node.is_constant_initializer(2),
        "Lookup4MatMul needs immutable UINT8[{bytes}] and FLOAT[{blocks}] initializers"
    );
    let (k, n) = if spec.transpose {
        (spec.cols, spec.rows)
    } else {
        (spec.rows, spec.cols)
    };
    let compatible = |a: i64, b: i64| a < 0 || b < 0 || a == b;
    crate::require!(
        x.dtype == y.dtype
            && !x.shape.is_empty()
            && x.shape.len() == y.shape.len()
            && compatible(x.shape[x.shape.len() - 1], k.into())
            && compatible(y.shape[y.shape.len() - 1], n.into())
            && x.shape
                .iter()
                .zip(&y.shape)
                .take(x.shape.len() - 1)
                .all(|(&a, &b)| compatible(a, b)),
        "Lookup4MatMul expects matching floating inputs [...,{k}] and results [...,{n}]"
    );
    Ok(())
}

pub(super) fn decode(node: &NodeDesc) -> Option<LookupMatMul<&TensorRef>> {
    let [_, packed, scales] = node.inputs.as_slice() else {
        return None;
    };
    let [y] = node.outputs.as_slice() else {
        return None;
    };
    if node.domain != DOMAIN
        || node.op_type != OP
        || node.since_version != 1
        || node.ints.len() != 5
        || node.int_arrays.len() != 1
        || !node.floats.is_empty()
        || !node.float_arrays.is_empty()
        || !node.strings.is_empty()
        || !node.string_arrays.is_empty()
        || !node.subgraphs.is_empty()
        || !node.tensors.is_empty()
    {
        return None;
    }
    let spec = Schema::parse(
        |k| node.ints.get(k).copied().unwrap_or(-1),
        node.int_arrays.get("codebook_bits")?,
        y.otype,
    )?;
    let (bytes, blocks) = spec.extents();
    let p = constant_metadata(packed, true)?;
    let s = constant_metadata(scales, true)?;
    if p.dtype != UINT8
        || s.dtype != FLOAT
        || p.shape != [bytes]
        || s.shape != [blocks]
        || p.count != bytes as usize
        || s.count != blocks as usize
    {
        return None;
    }
    Some(LookupMatMul {
        packed,
        scales,
        rows: spec.rows,
        cols: spec.cols,
        block: spec.block,
        transpose: spec.transpose,
        rounding: spec.rounding,
        book: spec.book,
        output_type: y.otype,
    })
}

#[test]
fn schema_rejects_truncated_or_inconsistent_recipes() {
    let mut attrs = HashMap::from([
        ("rows", 3),
        ("cols", 5),
        ("block_size", 8),
        ("transB", 0),
        ("round_to", 0),
    ]);
    let book = [0; 16];
    let spec = Schema::parse(|k| attrs[k], &book, FLOAT).unwrap();
    assert_eq!(spec.extents(), (8, 2));
    assert!(Schema::parse(|k| attrs[k], &book[..15], FLOAT).is_none());
    assert!(Schema::parse(|k| attrs[k], &[-1; 16], FLOAT).is_none());
    assert!(Schema::parse(|k| attrs[k], &book, HALF).is_none());
    for (key, bad) in [
        ("rows", 0),
        ("cols", i64::from(i32::MAX)),
        ("block_size", 3),
        ("transB", -1),
        ("round_to", 1),
    ] {
        let old = attrs.insert(key, bad).unwrap();
        assert!(Schema::parse(|k| attrs[k], &book, FLOAT).is_none(), "{key}");
        attrs.insert(key, old);
    }
    for dtype in [HALF, BF16] {
        attrs.insert("round_to", i64::from(dtype));
        assert!(Schema::parse(|k| attrs[k], &book, dtype).is_some());
        assert!(Schema::parse(|k| attrs[k], &book, FLOAT).is_some());
    }
}
