//! Graph decomposition of the ONNX ML inverse-normal approximation.

#[derive(Clone, Copy)]
pub enum Unary {
    Log,
    Sqrt,
}

#[derive(Clone, Copy)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Less,
    Equal,
}

pub trait Builder<Scalar = f32> {
    type Value;
    type Error;

    fn constant(&mut self, value: Scalar) -> Result<Self::Value, Self::Error>;
    fn unary(&mut self, op: Unary, input: &Self::Value) -> Result<Self::Value, Self::Error>;
    fn binary(
        &mut self,
        op: Binary,
        left: &Self::Value,
        right: &Self::Value,
    ) -> Result<Self::Value, Self::Error>;
    fn select(
        &mut self,
        condition: &Self::Value,
        yes: &Self::Value,
        no: &Self::Value,
    ) -> Result<Self::Value, Self::Error>;
}

pub fn lower<B: Builder>(b: &mut B, probability: &B::Value) -> Result<B::Value, B::Error> {
    bounded(
        b,
        probability,
        [0.0, 0.5, 1.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY],
        |b, p| {
            let selection = interior(b, p)?;
            b.select(&selection.condition, &selection.yes, &selection.no)
        },
    )
}

fn bounded<B: Builder<Scalar>, Scalar: Copy>(
    b: &mut B,
    probability: &B::Value,
    [zero, half, one, nan, neg_inf, inf]: [Scalar; 6],
    quantile: impl FnOnce(&mut B, &B::Value) -> Result<B::Value, B::Error>,
) -> Result<B::Value, B::Error> {
    let zero = b.constant(zero)?;
    let half = b.constant(half)?;
    let one = b.constant(one)?;
    let positive = b.binary(Binary::Less, &zero, probability)?;
    let below_one = b.binary(Binary::Less, probability, &one)?;
    let positive_p = b.select(&positive, probability, &half)?;
    let p = b.select(&below_one, &positive_p, &half)?;
    let quantile = quantile(b, &p)?;

    let nan = b.constant(nan)?;
    let neg_inf = b.constant(neg_inf)?;
    let inf = b.constant(inf)?;
    let valid_lower = b.select(&positive, &quantile, &nan)?;
    let valid = b.select(&below_one, &valid_lower, &nan)?;
    let at_zero = b.binary(Binary::Equal, probability, &zero)?;
    let at_one = b.binary(Binary::Equal, probability, &one)?;
    let with_zero = b.select(&at_zero, &neg_inf, &valid)?;
    b.select(&at_one, &inf, &with_zero)
}

/// Float64 counterpart of the portable ONNX-ML scalar approximation.
pub fn lower_wide<B: Builder<f64>>(
    b: &mut B,
    probability: &B::Value,
) -> Result<B::Value, B::Error> {
    bounded(
        b,
        probability,
        [0.0, 0.5, 1.0, f64::NAN, f64::NEG_INFINITY, f64::INFINITY],
        wide_interior,
    )
}

fn wide_interior<B: Builder<f64>>(b: &mut B, p: &B::Value) -> Result<B::Value, B::Error> {
    macro_rules! op {
        ($kind:ident, $x:expr, $y:expr) => {
            b.binary(Binary::$kind, &$x, &$y)?
        };
    }

    let zero = b.constant(0.0)?;
    let half = b.constant(0.5)?;
    let one = b.constant(1.0)?;
    let two = b.constant(2.0)?;
    let four = b.constant(4.0)?;
    let center_limit = b.constant(0.0001)?;
    let tail_limit = b.constant(0.25)?;
    let twice = b.binary(Binary::Mul, &two, p)?;
    let z = op!(Sub, twice, one);
    let square = op!(Mul, z, z);
    let near_center = op!(Less, square, center_limit);
    let not_tail = op!(Less, square, tail_limit);

    let negative_square = op!(Sub, zero, square);
    let half_square = op!(Mul, half, square);
    let correction = op!(Add, one, half_square);
    let center_log = op!(Mul, negative_square, correction);
    let complement_z = op!(Sub, one, square);
    let safe_complement = b.select(&not_tail, &complement_z, &one)?;
    let middle_log = b.unary(Unary::Log, &safe_complement)?;
    let complement_p = b.binary(Binary::Sub, &one, p)?;
    let four_p = b.binary(Binary::Mul, &four, p)?;
    let tail_product = op!(Mul, four_p, complement_p);
    let tail_log = b.unary(Unary::Log, &tail_product)?;
    let outer_log = b.select(&not_tail, &middle_log, &tail_log)?;
    let logarithm = b.select(&near_center, &center_log, &outer_log)?;

    const A: f64 = 0.147;
    let a = b.constant(A)?;
    let c = b.constant(2.0 / (std::f64::consts::PI * A))?;
    let log_half = op!(Mul, half, logarithm);
    let v = op!(Add, c, log_half);
    let neg_log = op!(Sub, zero, logarithm);
    let offset = op!(Div, neg_log, a);
    let vv = op!(Mul, v, v);
    let radicand = op!(Add, vv, offset);
    let root = b.unary(Unary::Sqrt, &radicand)?;
    let root_plus_v = op!(Add, root, v);
    let direct = op!(Sub, root, v);
    let v_negative = op!(Less, v, zero);
    let denominator = b.select(&v_negative, &one, &root_plus_v)?;
    let rationalized = op!(Div, offset, denominator);
    let square = b.select(&v_negative, &direct, &rationalized)?;
    let twice_square = op!(Mul, two, square);
    let magnitude = b.unary(Unary::Sqrt, &twice_square)?;
    let negative = op!(Less, z, zero);
    let neg_magnitude = op!(Sub, zero, magnitude);
    b.select(&negative, &neg_magnitude, &magnitude)
}

/// The two numerical paths of the final elementwise selection.
pub struct Selection<V> {
    pub condition: V,
    pub yes: V,
    pub no: V,
}

/// Decompose Probit when the caller has proved `0 < probability < 1` for every
/// element. The caller binds the final selection to its desired output.
pub fn interior<B: Builder>(
    b: &mut B,
    probability: &B::Value,
) -> Result<Selection<B::Value>, B::Error> {
    macro_rules! op {
        ($kind:ident, $x:expr, $y:expr) => {
            b.binary(Binary::$kind, &$x, &$y)?
        };
    }

    let zero = b.constant(0.0)?;
    let half = b.constant(0.5)?;
    let one = b.constant(1.0)?;
    let two = b.constant(2.0)?;
    let twice = b.binary(Binary::Mul, &two, probability)?;
    let z = op!(Sub, twice, one);
    let zz = op!(Mul, z, z);
    let small_limit = b.constant(0.0625)?;
    let middle_limit = b.constant(0.25)?;
    let near_center = op!(Less, zz, small_limit);
    let not_tail = op!(Less, zz, middle_limit);

    // Factor the center series before taking a square root, so a rounded
    // Float16 log or subnormal z² cannot discard the quantile's leading term.
    let third = b.constant(1.0 / 3.0)?;
    let correction = op!(Mul, third, zz);
    let series_inner = op!(Add, half, correction);
    let series_delta = op!(Mul, zz, series_inner);
    let series = op!(Add, one, series_delta);
    let neg_zz = op!(Sub, zero, zz);
    let center_log = op!(Mul, neg_zz, series);

    let complement_z = op!(Sub, one, zz);
    let safe_complement_z = b.select(&not_tail, &complement_z, &one)?;
    let middle_log = b.unary(Unary::Log, &safe_complement_z)?;
    // Scale only the extreme lower tail: subtracting two rounded logarithms
    // would otherwise lose accuracy for ordinary Float16 probabilities.
    let tail_scale_limit = b.constant(1.0 / 4096.0)?;
    let tiny = b.binary(Binary::Less, probability, &tail_scale_limit)?;
    let four = b.constant(4.0)?;
    let scale = b.constant(16_384.0)?;
    let log_scale_over_four = b.constant(4096.0f32.ln())?;
    let scale = b.select(&tiny, &scale, &four)?;
    let correction = b.select(&tiny, &log_scale_over_four, &zero)?;
    let complement_p = b.binary(Binary::Sub, &one, probability)?;
    let scaled_p = b.binary(Binary::Mul, &scale, probability)?;
    let scaled_product = op!(Mul, scaled_p, complement_p);
    let scaled_log = b.unary(Unary::Log, &scaled_product)?;
    let tail_log = op!(Sub, scaled_log, correction);
    let outer_log = b.select(&not_tail, &middle_log, &tail_log)?;
    let logarithm = b.select(&near_center, &center_log, &outer_log)?;

    let a = b.constant(0.147)?;
    let c = b.constant(2.0 / (std::f32::consts::PI * 0.147))?;
    let log_half = op!(Mul, logarithm, half);
    let v = op!(Add, c, log_half);
    let neg_log = op!(Sub, zero, logarithm);
    let offset = op!(Div, neg_log, a);
    let vv = op!(Mul, v, v);
    let radicand = op!(Add, vv, offset);
    let root = b.unary(Unary::Sqrt, &radicand)?;
    let root_plus_v = op!(Add, root, v);
    let direct = op!(Sub, root, v);
    let rationalized = op!(Div, offset, root_plus_v);
    let v_negative = op!(Less, v, zero);
    let square = b.select(&v_negative, &direct, &rationalized)?;
    let twice_square = op!(Mul, two, square);
    let magnitude = b.unary(Unary::Sqrt, &twice_square)?;
    let negative = op!(Less, z, zero);
    let neg_magnitude = op!(Sub, zero, magnitude);
    let outer = b.select(&negative, &neg_magnitude, &magnitude)?;

    let numerator = op!(Mul, two, series);
    let denominator = op!(Mul, a, root_plus_v);
    let factor = op!(Div, numerator, denominator);
    let scale = b.unary(Unary::Sqrt, &factor)?;
    let center = op!(Mul, z, scale);
    Ok(Selection {
        condition: near_center,
        yes: center,
        no: outer,
    })
}
