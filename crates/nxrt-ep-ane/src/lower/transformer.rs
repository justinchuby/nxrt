//! Keep attention scores and pointwise projection epilogues inside one MIL program.
use super::*;
use nxrt_ep_api::attention_window::AttentionWindow;

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub(crate) enum Activation {
    Gelu,
    GeluTanh,
    Silu,
}

impl Activation {
    pub(crate) fn apply(
        self,
        b: &Builder,
        x: &Tensor,
    ) -> std::result::Result<Tensor, ane::GraphError> {
        match self {
            // The built-in GELU showed ~0.006 absolute error on small inputs.
            // Keep the requested formula inside the projection.
            Self::Gelu | Self::GeluTanh => {
                let gate = if self == Self::Gelu {
                    let u =
                        b.multiplication(x, &b.constant(&[std::f32::consts::FRAC_1_SQRT_2], [1])?)?;
                    b.erf(&u)?
                } else {
                    let x2 = b.multiplication(x, x)?;
                    let z = b.multiplication(&x2, &b.constant(&[0.044715], [1])?)?;
                    let z = b.addition(&z, &b.constant(&[1.], [1])?)?;
                    b.scaled_tanh(
                        &b.multiplication(x, &z)?,
                        1.,
                        (2. / std::f32::consts::PI).sqrt(),
                    )?
                };
                let gate = b.addition(&gate, &b.constant(&[1.], [1])?)?;
                b.multiplication(&b.multiplication(x, &b.constant(&[0.5], [1])?)?, &gate)
            }
            Self::Silu => swish(b, x, 1.0),
        }
    }
}

// Folding alpha into scaled_tanh avoids a separate scale and the ANE
// sigmoid approximation. Only the gate argument is scaled.
pub(super) fn swish(
    b: &Builder,
    x: &Tensor,
    alpha: f32,
) -> std::result::Result<Tensor, ane::GraphError> {
    let half = b.constant(&[0.5], [1])?;
    let gate = b.addition(&b.scaled_tanh(x, 0.5, alpha * 0.5)?, &half)?;
    b.multiplication(x, &gate)
}

pub(crate) enum Mask<'a> {
    None,
    Window(AttentionWindow, usize),
    // Numeric visibility, one for an allowed key. The caller checks that
    // every query has a visible key before dispatching this specialization.
    Visible(&'a Tensor),
    // ONNX also permits rows with no visible keys.
    Boolean(&'a Tensor),
    Additive(&'a Tensor),
}

// Keep the key axis intact for softmax. Size the initial split from the
// FP16 score footprint and bound graph expansion for large specializations.
const MAX_SCORE_TILES: usize = 64;
pub(crate) fn query_tile(batch: usize, heads: usize, rows: usize, keys: usize) -> Option<usize> {
    const SCORE_BYTES: usize = 32 << 20;
    let row_bytes = batch
        .checked_mul(heads)?
        .checked_mul(keys)?
        .checked_mul(2)?;
    let capacity = SCORE_BYTES.checked_div(row_bytes)?.max(1);
    let blocks = rows.div_ceil(capacity).min(MAX_SCORE_TILES);
    (blocks > 1).then(|| rows.div_ceil(blocks))
}

pub(crate) fn tiled_attention(
    b: &Builder,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    transpose_k: bool,
    tile: usize,
    stabilize: bool,
) -> std::result::Result<Tensor, ane::GraphError> {
    let rows = q.shape()[2];
    let blocks = rows.div_ceil(tile);
    let heads = q.shape()[1];
    // Where the split divides heads evenly, shrink the K/V working set
    // alongside Q. Halve the query range within each head group so that
    // scores and probabilities together fit the original score target.
    if heads.is_multiple_of(blocks) && blocks <= MAX_SCORE_TILES / 2 && rows.is_multiple_of(2) {
        let sizes = vec![heads / blocks; blocks];
        let mut parts = Vec::with_capacity(blocks);
        for ((query, key), value) in b
            .split(q, &sizes, 1)?
            .into_iter()
            .zip(b.split(k, &sizes, 1)?)
            .zip(b.split(v, &sizes, 1)?)
        {
            parts.push(query_chunks(
                b,
                &query,
                &key,
                &value,
                transpose_k,
                rows / 2,
                stabilize,
            )?);
        }
        return b.concat(&parts.iter().collect::<Vec<_>>(), 1, false);
    }
    query_chunks(b, q, k, v, transpose_k, tile, stabilize)
}

// Long, diffuse softmax rows can lose small products in the ANE value
// reduction. Lift V by six binary exponents once per KV head, before
// slicing it. A normalized weighted average is bounded by the peak of
// that head. Leave one bit of headroom for rounding and keep large heads
// on their original path. Grouped queries share the same inverse factor.
fn attention_values(
    b: &Builder,
    v: &Tensor,
    rows: usize,
    visible: usize,
) -> std::result::Result<(Tensor, Option<Tensor>), ane::GraphError> {
    if rows < 1024 || visible < 1024 {
        return Ok((*v, None));
    }
    let peak = b.reduction_maximum(&b.absolute(v)?, &[-2, -1])?;
    let safe = b.less_than_or_equal_to(&peak, &b.constant(&[512.], [1])?)?;
    let one = b.constant(&[1.], [1])?;
    let factor = |x| b.select(&safe, &b.constant(&[x], [1])?, &one);
    Ok((b.multiplication(v, &factor(64.)?)?, Some(factor(1. / 64.)?)))
}

fn restore_values(
    b: &Builder,
    output: Tensor,
    inverse: Option<Tensor>,
) -> std::result::Result<Tensor, ane::GraphError> {
    match inverse {
        Some(scale) => b.multiplication(&output, &scale),
        None => Ok(output),
    }
}

fn query_chunks(
    b: &Builder,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    transpose_k: bool,
    tile: usize,
    stabilize: bool,
) -> std::result::Result<Tensor, ane::GraphError> {
    let rows = q.shape()[2];
    let (v, inverse) = if stabilize {
        attention_values(b, v, rows, v.shape()[2])?
    } else {
        (*v, None)
    };
    let sizes = (0..rows)
        .step_by(tile)
        .map(|i| tile.min(rows - i))
        .collect::<Vec<_>>();
    let mut parts = Vec::with_capacity(sizes.len());
    for query in b.split(q, &sizes, 2)? {
        let scores = b.matrix_multiplication(&query, k, false, transpose_k)?;
        parts.push(b.matrix_multiplication(&b.soft_max(&scores, -1)?, &v, false, false)?);
    }
    restore_values(
        b,
        b.concat(&parts.iter().collect::<Vec<_>>(), 2, false)?,
        inverse,
    )
}

// Compare the query index to a shifted key index. Indices outside the
// query tile are indistinguishable on the same side of every comparison.
// The two sentinels and every query index are exactly representable in FP16.
const MAX_WINDOW_ROWS: usize = 2048;

fn relative_key(key: usize, origin: i64, rows: usize) -> f32 {
    (key as i64 - origin).clamp(-1, rows as i64) as f32
}

const CAUSAL_ROWS: usize = 64;

// Smaller causal blocks avoid work above the diagonal, at the cost of
// reading the same KV prefix more often. Limit the two FP16 banks to
// 2 MiB combined and keep the original grid for long or sliding windows.
fn compact_causal(mask: &Mask<'_>, rows: usize, k: &Tensor, v: &Tensor) -> bool {
    matches!(
        mask,
        Mask::Window(
            AttentionWindow {
                left: None,
                right: Some(0)
            },
            0
        )
    ) && (1024..=CAUSAL_ROWS * MAX_SCORE_TILES).contains(&rows)
        && nxrt_ir::checked_numel(k.shape())
            .and_then(|n| n.checked_add(nxrt_ir::checked_numel(v.shape())?))
            .is_some_and(|n| n <= 1024 * 1024)
}

fn window_tile(window: AttentionWindow, len: usize) -> Option<usize> {
    let tile = 256.max(len.div_ceil(MAX_SCORE_TILES));
    let left = window.left.unwrap_or(len as i64);
    let right = window.right.unwrap_or(len as i64);
    // Long inputs need exact row indices. Otherwise split only for a
    // narrow band or a triangular mask with little lookahead/lookbehind.
    let band = left.saturating_add(right).saturating_add(tile as i64);
    (len > MAX_WINDOW_ROWS
        || band <= (len / 2) as i64
        || (len >= 1024 && left.min(right) <= (len / 8) as i64))
        .then_some(tile)
}

pub(crate) fn attention(
    b: &Builder,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: Option<f32>,
    mask: Mask<'_>,
    stabilize: bool,
) -> Result<Tensor> {
    let invalid = || {
        error(
            "ANE Attention needs nonempty [batch, heads, sequence, width] Q/K/V, matching batch and KV geometry, integral head groups and a finite positive FP16 scale. Use the host path for other layouts",
        )
    };
    let ([batch, h, s, d], [kb, kh, t, kd], [vb, vh, vt, vd]) = (q.shape(), k.shape(), v.shape())
    else {
        return Err(invalid());
    };
    let (batch, h, s, d, kh, t, vd) = (*batch, *h, *s, *d, *kh, *t, *vd);
    let scale = scale.unwrap_or_else(|| 1. / (d as f32).sqrt());
    if batch != *kb
        || batch != *vb
        || d != *kd
        || kh != *vh
        || t != *vt
        || kh == 0
        || !h.is_multiple_of(kh)
        || !(0.0..=65504.).contains(&scale)
        || half::f16::from_f32(scale) == half::f16::ZERO
        || [batch, h, s, d, kh, t, vd].contains(&0)
    {
        return Err(invalid());
    }
    // A full window can use the unmasked query tiler.
    let mask = match mask {
        Mask::Window(w, 0)
            if s == t
                && [w.left, w.right]
                    .into_iter()
                    .flatten()
                    .all(|d| d >= (s - 1) as i64) =>
        {
            Mask::None
        }
        mask => mask,
    };
    let rows = s
        .checked_mul(h / kh)
        .filter(|&x| x <= i32::MAX as usize)
        .ok_or_else(invalid)?;
    let dense_tile = if matches!(mask, Mask::None) {
        query_tile(batch, kh, rows, t)
    } else {
        None
    };
    // Dense tiling prepares each disjoint head group in query_chunks.
    let visible = match mask {
        Mask::Window(
            AttentionWindow {
                left: Some(l),
                right: Some(r),
            },
            _,
        ) => l.saturating_add(r).saturating_add(1).min(t as i64) as usize,
        _ => t,
    };
    let (values, inverse) = if !stabilize || dense_tile.is_some() {
        (*v, None)
    } else {
        attention_values(b, v, s, visible).map_err(error)?
    };
    let v = &values;
    // Split the scale to limit score overflow. A power-of-two factor
    // preserves the query mantissa and rounds only the key multiplier.
    let q_scale = 2f32.powi((0.5 * scale.log2()).round() as i32);
    let scale_key = |k: &Tensor| b.multiplication(k, &b.constant(&[scale / q_scale], [1])?);
    let compact = compact_causal(&mask, s, k, v);
    let build = |q: &Tensor,
                 k: &Tensor,
                 v: &Tensor,
                 mask: Mask<'_>|
     -> std::result::Result<_, ane::GraphError> {
        let (s, t) = (q.shape()[2], k.shape()[2]);
        let rows = s * (h / kh);
        // Fold query groups into rows. KV is never expanded or tiled across heads.
        let q = b.reshape(q, [batch, kh, rows, d])?;
        let q = b.multiplication(&q, &b.constant(&[q_scale], [1])?)?;
        let k = if compact { *k } else { scale_key(k)? };
        if let Some(tile) = dense_tile {
            let output = tiled_attention(b, &q, &k, v, true, tile, stabilize)?;
            return b.reshape(&output, [batch, h, s, vd]);
        }
        let scores = b.matrix_multiplication(&q, &k, false, true)?;
        let scores = b.reshape(&scores, [batch, h, s, t])?;
        let scores = match mask {
            Mask::None => scores,
            Mask::Additive(bias) => b.addition(&scores, bias)?,
            Mask::Window(window, offset) => {
                // Broadcast linear-size bounds across heads instead of embedding a
                // dense visibility matrix. Every row includes its own key.
                let rows: Vec<_> = (0..s).map(|i| i as f32).collect();
                let limits = b.constant(&rows, [s, 1])?;
                let hidden = b.constant(&[f32::NEG_INFINITY], [1])?;
                let mut masked = scores;
                for left in [true, false] {
                    let bound = if left { window.left } else { window.right };
                    let Some(distance) = bound.filter(|&d| d < (t - 1) as i64) else {
                        continue;
                    };
                    let origin = offset as i64 + if left { -distance } else { distance };
                    let positions: Vec<_> = (0..t).map(|i| relative_key(i, origin, s)).collect();
                    let keys = b.constant(&positions, [1, t])?;
                    let allowed = if left {
                        b.greater_than_or_equal_to(&keys, &limits)?
                    } else {
                        b.greater_than_or_equal_to(&limits, &keys)?
                    };
                    masked = b.select(&allowed, &masked, &hidden)?;
                }
                masked
            }
            Mask::Visible(m) | Mask::Boolean(m) => b.select(
                &b.greater_than(m, &b.constant(&[0.], [1])?)?,
                &scores,
                &b.constant(&[f32::NEG_INFINITY], [1])?,
            )?,
        };
        // The device compiler can lose width-axis Softmax attributes for a
        // two-key score matrix. Duplicate the domain and restore its mass.
        let weights = if t == 2 {
            let wide = b.concat(&[&scores, &scores], 3, false)?;
            let probabilities = b.soft_max(&wide, -1)?;
            let pair = b.slice(&probabilities, [0; 4], [batch, h, s, 2])?;
            b.addition(&pair, &pair)?
        } else {
            b.soft_max(&scores, -1)?
        };
        // Softmax of a fully hidden row can be NaN. Select rather than
        // multiply by zero so it contributes exactly zero to the result.
        let weights = if let Mask::Boolean(m) | Mask::Additive(m) = mask {
            let zero = b.constant(&[0.], [1])?;
            let threshold = match mask {
                Mask::Additive(_) => b.constant(&[f32::NEG_INFINITY], [1])?,
                _ => zero,
            };
            b.select(&b.greater_than(m, &threshold)?, &weights, &zero)?
        } else {
            weights
        };
        let weights = b.reshape(&weights, [batch, kh, rows, t])?;
        let out = b.matrix_multiplication(&weights, v, false, false)?;
        b.reshape(&restore_values(b, out, inverse)?, [batch, h, s, vd])
    };
    if let Mask::Window(window, offset) = mask {
        if s.checked_add(offset) != Some(t) {
            return Err(error(
                "windowed ANE Attention requires queries ending at the last key",
            ));
        }
        if s > MAX_WINDOW_ROWS * MAX_SCORE_TILES {
            return Err(error("windowed ANE Attention exceeds the query tile limit"));
        }
        let tile = if compact {
            Some(CAUSAL_ROWS)
        } else {
            window_tile(window, s)
        };
        if let Some(tile) = tile {
            // Scale the common prefix once before taking overlapping slices.
            let k = if compact {
                scale_key(k).map_err(error)?
            } else {
                *k
            };
            // The endpoints bound the union of visible keys. Rebase before
            // forming the mask so no absolute index is ever rounded to FP16.
            let mut parts = Vec::with_capacity(s.div_ceil(tile));
            for start in (0..s).step_by(tile) {
                let count = tile.min(s - start);
                let (lo, _) = window.key_range((offset + start) as i64, t, false);
                let (_, hi) = window.key_range((offset + start + count - 1) as i64, t, false);
                let slice = |x: &Tensor, first, len| {
                    b.slice(
                        x,
                        [0, 0, first, 0],
                        [batch, x.shape()[1], len, x.shape()[3]],
                    )
                    .map_err(error)
                };
                parts.push(
                    build(
                        &slice(q, start, count)?,
                        &slice(&k, lo, hi - lo)?,
                        &slice(v, lo, hi - lo)?,
                        Mask::Window(window, offset + start - lo),
                    )
                    .map_err(error)?,
                );
            }
            return b
                .concat(&parts.iter().collect::<Vec<_>>(), 2, false)
                .map_err(error);
        }
    }
    build(q, k, v, mask).map_err(error)
}

// Per-token caches are shared by all heads. Keep the unrotated suffix
// separate so partial RoPE never copies or expands the coefficient tables.
pub(super) fn rotary(
    b: &Builder,
    n: &Node,
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<Tensor> {
    let invalid = || {
        error(
            "RotaryEmbedding requires packed [B,S,H*D] with num_heads or [B,H,S,D], even rotary width <= D and matching [B,S,rotary_width/2] caches",
        )
    };
    let mut heads = 0;
    let mut dim = 0;
    let mut adjacent = false;
    for (key, a) in &n.attributes {
        let v = usize::try_from(a.as_int().ok_or_else(invalid)?).map_err(|_| invalid())?;
        match key.as_str() {
            "num_heads" => heads = v,
            "rotary_embedding_dim" => dim = v,
            "interleaved" if v <= 1 => adjacent = v == 1,
            _ => return Err(invalid()),
        }
    }
    let (shape, cache) = match *x.shape() {
        [batch, seq, width] if heads > 0 && width.is_multiple_of(heads) => {
            ([batch, seq, heads, width / heads], [batch, seq, 1])
        }
        [batch, h, seq, d] if heads == 0 || heads == h => ([batch, h, seq, d], [batch, 1, seq]),
        _ => return Err(invalid()),
    };
    let [batch, m, h, depth] = shape;
    if dim == 0 {
        dim = depth;
    }
    let half = dim / 2;
    if half == 0
        || dim > depth
        || dim % 2 != 0
        || cos.shape() != sin.shape()
        || cos.shape() != [batch, cache[1] * cache[2], half]
    {
        return Err(invalid());
    }
    let build = || -> std::result::Result<Tensor, ane::GraphError> {
        let input = if x.shape() == shape {
            *x
        } else {
            b.reshape(x, shape)?
        };
        let c = b.reshape(cos, [batch, cache[1], cache[2], half])?;
        let s = b.reshape(sin, [batch, cache[1], cache[2], half])?;
        let part = |offset| {
            if adjacent {
                b.strided_slice(
                    &input,
                    &[0, 0, 0, offset],
                    &[batch, m, h, dim],
                    &[1, 1, 1, 2],
                )
            } else {
                b.slice(&input, [0, 0, 0, offset * half], [batch, m, h, half])
            }
        };
        let a = part(0)?;
        let z = part(1)?;
        let real = b.subtraction(&b.multiplication(&a, &c)?, &b.multiplication(&z, &s)?)?;
        let imag = b.addition(&b.multiplication(&z, &c)?, &b.multiplication(&a, &s)?)?;
        let mut y = b.concat(&[&real, &imag], 3, adjacent)?;
        if depth > dim {
            let tail = b.slice(&input, [0, 0, 0, dim], [batch, m, h, depth - dim])?;
            y = b.concat(&[&y, &tail], 3, false)?;
        }
        if let [batch, seq, width] = *x.shape() {
            b.reshape(&y, [batch, seq, width])
        } else {
            Ok(y)
        }
    };
    build().map_err(error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId};

    #[test]
    fn value_scaling_is_per_kv_head_and_skips_short_reductions() {
        let b = Builder::new();
        let v = b.placeholder([2, 3, 4096, 16], Float16).unwrap();
        for (rows, visible, scaled) in
            [(1023, 4096, false), (4096, 1023, false), (1024, 1024, true)]
        {
            let (values, inverse) = attention_values(&b, &v, rows, visible).unwrap();
            assert_eq!(values.shape(), v.shape());
            assert_eq!(inverse.is_some(), scaled);
            if let Some(scale) = inverse {
                assert_eq!(scale.shape(), &[2, 3, 1, 1]);
            } else {
                assert_eq!(values, v);
            }
        }
    }

    #[test]
    fn causal_tiles_bound_kv_traffic_and_share_the_key_scale() {
        let causal = AttentionWindow {
            left: None,
            right: Some(0),
        };
        for (rows, depth, value_depth, expected) in [
            (1023, 64, 64, false),
            (1024, 64, 64, true),
            (1024, 64, 65, false),
            (4096, 16, 16, true),
            (4097, 8, 8, false),
        ] {
            let b = Builder::new();
            let k = b.placeholder([1, 8, rows, depth], Float16).unwrap();
            let v = b.placeholder([1, 8, rows, value_depth], Float16).unwrap();
            assert_eq!(
                compact_causal(&Mask::Window(causal, 0), rows, &k, &v),
                expected
            );
            assert!(!compact_causal(&Mask::Window(causal, 1), rows, &k, &v));
            let local = AttentionWindow {
                left: Some(64),
                ..causal
            };
            assert!(!compact_causal(&Mask::Window(local, 0), rows, &k, &v));
        }
        let b = Builder::new();
        let [q, k, v] = std::array::from_fn(|_| b.placeholder([1, 2, 1025, 16], Float16).unwrap());
        let y = attention(&b, &q, &k, &v, None, Mask::Window(causal, 0), false).unwrap();
        let program = b.program(&[y], &[Float16]).unwrap();
        let ops = program.operations();
        assert_eq!(ops.iter().filter(|op| *op == "softmax").count(), 17);
        assert_eq!(ops.iter().filter(|op| *op == "mul").count(), 18);
    }

    #[test]
    fn window_tiles_bound_graph_size_and_query_indices() {
        let tile = |len, left, right| window_tile(AttentionWindow { left, right }, len);
        assert_eq!(tile(768, Some(64), Some(64)), Some(256));
        assert_eq!(tile(768, Some(64), Some(65)), None);
        assert_eq!(tile(1024, None, Some(128)), Some(256));
        assert_eq!(tile(1024, None, Some(129)), None);
        assert_eq!(tile(4096, Some(0), None), Some(256));
        assert_eq!(tile(2048, Some(i64::MAX), Some(i64::MAX)), None);
        assert_eq!(tile(32768, Some(1538), Some(0)), Some(512));
        assert_eq!(
            tile(MAX_SCORE_TILES * MAX_WINDOW_ROWS, None, Some(0)),
            Some(MAX_WINDOW_ROWS)
        );
    }

    #[test]
    fn shifted_half_keys_keep_both_window_edges_exact() {
        for (offset, rows, keys) in [(0, 257, 4097), (2049, 2048, 4097), (8191, 2, 8193)] {
            for distance in [0, 1, 127, 2049, 4096] {
                let w = AttentionWindow {
                    left: Some(distance),
                    right: Some(distance),
                };
                for row in [0, rows / 2, rows - 1] {
                    let (lo, hi) = w.key_range((offset + row) as i64, keys, false);
                    for key in 0..keys {
                        let shifted =
                            |origin| half::f16::from_f32(relative_key(key, origin, rows)).to_f32();
                        assert_eq!(shifted(offset as i64 - distance) >= row as f32, key >= lo);
                        assert_eq!(shifted(offset as i64 + distance) <= row as f32, key < hi);
                    }
                }
            }
        }
    }

    #[test]
    fn query_tiles_preserve_tail_and_value_width() {
        let b = Builder::new();
        let q = b.placeholder([1, 2, 17, 16], Float16).unwrap();
        let v = b.placeholder([1, 2, 32, 64], Float16).unwrap();
        for (transpose, shape) in [(true, [1, 2, 32, 16]), (false, [1, 2, 16, 32])] {
            let k = b.placeholder(shape, Float16).unwrap();
            let result = tiled_attention(&b, &q, &k, &v, transpose, 8, true).unwrap();
            assert_eq!(result.shape(), &[1, 2, 17, 64]);
        }
        assert_eq!(query_tile(1, 8, 4096, 4096), Some(512));
        assert_eq!(query_tile(1, 8, 4096, 77), None);
        assert_eq!(query_tile(usize::MAX, 8, 4096, 4096), None);
    }

    #[test]
    fn packed_attention_checks_head_geometry_and_restores_value_width() {
        let b = Builder::new();
        let q = b.placeholder([2, 16, 128], Float16).unwrap();
        let k = b.placeholder([2, 32, 64], Float16).unwrap();
        let v = b.placeholder([2, 32, 32], Float16).unwrap();
        let mut a = Node::new(NodeId(0), "Attention", vec![], vec![]);
        a.attributes.insert("q_num_heads".into(), Attribute::Int(4));
        assert!(op(&b, &a, 29, &[q, k, v], false).is_err());
        for heads in [0, 3, 4] {
            a.attributes
                .insert("kv_num_heads".into(), Attribute::Int(heads));
            assert!(op(&b, &a, 29, &[q, k, v], false).is_err());
        }
        a.attributes
            .insert("kv_num_heads".into(), Attribute::Int(2));
        assert_eq!(
            op(&b, &a, 29, &[q, k, v], false).unwrap().shape(),
            &[2, 16, 64]
        );
    }

    #[test]
    fn explicit_heads_must_match_unpacked_attention() {
        let b = Builder::new();
        let q = b.placeholder([1, 4, 16, 32], Float16).unwrap();
        let k = b.placeholder([1, 2, 16, 32], Float16).unwrap();
        let mut n = Node::new(NodeId(0), "Attention", vec![], vec![]);
        for (hq, hk, valid) in [(4, 2, true), (2, 2, false), (4, 4, false), (4, -1, false)] {
            n.attributes
                .insert("q_num_heads".into(), Attribute::Int(hq));
            n.attributes
                .insert("kv_num_heads".into(), Attribute::Int(hk));
            assert_eq!(op(&b, &n, 29, &[q, k, k], false).is_ok(), valid);
        }
    }

    #[test]
    fn layer_norm_broadcasts_scale_and_bias_independently() {
        let b = Builder::new();
        let x = b.placeholder([1, 3, 16], Float16).unwrap();
        let unit = b.placeholder([1], Float16).unwrap();
        let channels = b.placeholder([16], Float16).unwrap();
        let bad = b.placeholder([3], Float16).unwrap();
        let n = Node::new(NodeId(0), "LayerNormalization", vec![], vec![]);
        for args in [[x, unit, channels], [x, channels, unit], [x, unit, unit]] {
            assert_eq!(op(&b, &n, 29, &args, false).unwrap().shape(), x.shape());
        }
        assert!(op(&b, &n, 29, &[x, bad], false).is_err());
        assert!(op(&b, &n, 29, &[x, unit, bad], false).is_err());
    }

    #[test]
    fn full_rotary_requires_token_caches_and_supported_revision() {
        let b = Builder::new();
        let x = b.placeholder([2, 3, 64], Float16).unwrap();
        let cache = b.placeholder([2, 3, 8], Float16).unwrap();
        let mut n = Node::new(NodeId(0), "RotaryEmbedding", vec![], vec![]);
        assert!(op(&b, &n, 29, &[x, cache, cache], false).is_err());
        n.attributes.insert("num_heads".into(), Attribute::Int(4));
        assert_eq!(
            op(&b, &n, 29, &[x, cache, cache], false).unwrap().shape(),
            x.shape()
        );
        assert!(op(&b, &n, 22, &[x, cache, cache], false).is_err());
        assert!(op(&b, &n, 29, &[x, cache, x], false).is_err());
        n.attributes.insert("interleaved".into(), Attribute::Int(2));
        assert!(op(&b, &n, 29, &[x, cache, cache], false).is_err());
    }

    #[test]
    fn decline_invalid_attention_and_gelu_signatures() {
        let b = Builder::new();
        let q = b.placeholder([1, 4, 16, 32], Float16).unwrap();
        let k = b.placeholder([1, 3, 16, 32], Float16).unwrap();
        let mut a = Node::new(NodeId(0), "Attention", vec![], vec![]);
        assert!(op(&b, &a, 22, &[q, q, q], false).is_err());
        assert!(op(&b, &a, 23, &[q, k, k], false).is_err());
        assert!(op(&b, &a, 23, &[q, q, q, q], false).is_err());
        assert!(op(&b, &a, 23, &[q, q, q], false).is_ok());
        a.attributes.insert("softcap".into(), Attribute::Float(1.));
        assert!(op(&b, &a, 23, &[q, q, q], false).is_err());
        let mut g = Node::new(NodeId(1), "Gelu", vec![], vec![]);
        assert!(op(&b, &g, 19, &[q], false).is_err());
        assert!(op(&b, &g, 20, &[q], false).is_ok());
        g.attributes
            .insert("approximate".into(), Attribute::String(b"approx".to_vec()));
        assert!(op(&b, &g, 20, &[q], false).is_err());
    }
}
