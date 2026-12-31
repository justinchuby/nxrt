//! Native projection arithmetic. Slot 4 is reserved for group indices and
//! must be absent. Slot 5 adds a vector or a residual after the product,
//! slot 6 applies RMS normalization to X before the product.
use super::*;
use nxrt_ir::Shape;

pub(crate) const OP: &str = "FusedProjectionNBits";
pub(crate) const POST: &str = "add_after_round";

pub(crate) fn native(n: &Node) -> bool {
    n.domain() == CUDA_DOMAIN && n.op_type == OP
}

pub(super) fn stamp(n: &mut Node, post: bool, epsilon: Option<f32>) {
    StandaloneCudaRewrite::stamp(n, OP);
    n.attributes
        .insert(POST.into(), Attribute::Int(post.into()));
    if let Some(e) = epsilon {
        n.attributes.insert("epsilon".into(), Attribute::Float(e));
    }
}

pub(super) fn geometry(n: &Node) -> Option<(usize, usize, usize, usize)> {
    let positive = |name: &str| {
        usize::try_from(n.attr(name)?.as_int()?)
            .ok()
            .filter(|&v| v > 0)
    };
    let k = positive("K")?;
    let width = positive("N")?;
    let block = positive("block_size")?;
    let bits = if n.attr("bits").is_some() {
        positive("bits")?
    } else {
        4
    };
    let rms = n.inputs().len() == 7;
    let post = n.attr(POST)?.as_int()?;
    if !matches!(
        n.inputs(),
        [Some(_), Some(_), Some(_), _, None, Some(_)]
            | [Some(_), Some(_), Some(_), _, None, _, Some(_)]
    ) || !matches!(post, 0 | 1)
        || (post == 1 && n.inputs()[5].is_none())
        || (post == 0 && !rms)
        || !matches!(bits, 4 | 8)
        || block < 16
        || !block.is_power_of_two()
        || (rms
            && (!rmsnorm_fusion_supports_block_size(block as i64)
                || k > width
                || !k.is_multiple_of(RMSNORM_FUSION_WARP_HALF4_MULTIPLE)
                || StandaloneCudaRewrite::epsilon(n).is_none()))
        || n.attr("epsilon").is_some() != rms
        || !native_projection_geometry(n)
        || !n.attributes.iter().all(|(name, v)| match name.as_str() {
            "K"
            | "N"
            | "block_size"
            | "bits"
            | POST
            | "epsilon"
            | "weight_prepacked"
            | nxrt_optimizer::quantized_matmul::ROUND_AFFINE_WEIGHTS => true,
            "accuracy_level" => matches!(v.as_int(), Some(0..=4)),
            _ => false,
        })
    {
        return None;
    }
    width
        .checked_mul(k.div_ceil(block))?
        .checked_mul(block.checked_mul(bits)? / 8)?;
    Some((k, width, block, bits))
}

// Registry metadata can include placeholders, graph metadata is compact.
pub(super) fn accepts(n: &Node, s: &[Shape], t: &[DataType]) -> bool {
    let Some((k, width, block, bits)) = geometry(n) else {
        return false;
    };
    if s.len() != t.len() || (s.len() != n.inputs().len() && s.len() != n.input_values().count()) {
        return false;
    }
    let index = |i: usize| {
        if s.len() == n.inputs().len() {
            i
        } else {
            n.inputs()[..i].iter().flatten().count()
        }
    };
    let blocks = k.div_ceil(block);
    let rms = n.inputs().len() == 7;
    if !matches!(t[0], DataType::Float16 | DataType::Float32)
        || s[0].last() != Some(&Dim::Static(k))
        || t[1] != DataType::Uint8
        || s[1]
            != [
                Dim::Static(width),
                Dim::Static(blocks),
                Dim::Static(block * bits / 8),
            ]
        || t[2] != t[0]
        || !private::scale_shape(&s[2], width, blocks)
        || (n.inputs()[3].is_some()
            && (t[3] != DataType::Uint8
                || !private::scale_shape(&s[3], width, (blocks * bits).div_ceil(8))))
    {
        return false;
    }
    if n.inputs()[5].is_some() {
        let b = index(5);
        if t[b] != t[0]
            || (s[b] != [Dim::Static(width)]
                && !(t[0] == DataType::Float16
                    && n.attr(POST).and_then(Attribute::as_int) == Some(1)
                    && s[b].last() == Some(&Dim::Static(width))
                    && s[b][..s[b].len() - 1] == s[0][..s[0].len() - 1]))
        {
            return false;
        }
    }
    !rms || (t[0] == DataType::Float16
        && matches!(t[index(6)], DataType::Float16 | DataType::Float32)
        && s[index(6)] == [Dim::Static(k)])
}

/// Native calls supply these fields on the wire. Only ORT's in-memory
/// checkpoint uses a Rust artifact to keep the advertised shape rule.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Arithmetic {
    pub post: bool,
    pub epsilon: Option<f32>,
    pub pair: bool,
    pub round_sigmoid: bool,
}

impl Arithmetic {
    pub(crate) fn read(n: &Node) -> Self {
        if native(n) || native_pair(n) {
            Self {
                post: native(n) && n.attr(POST).and_then(Attribute::as_int) == Some(1),
                epsilon: StandaloneCudaRewrite::epsilon(n),
                pair: native_pair(n),
                round_sigmoid: native_pair(n) && round_sigmoid(n),
            }
        } else {
            n.runtime_artifact::<Self>().copied().unwrap_or_default()
        }
    }
    pub(super) fn attach(self, n: &mut Node) {
        n.set_runtime_artifact(Arc::new(self))
    }
}
