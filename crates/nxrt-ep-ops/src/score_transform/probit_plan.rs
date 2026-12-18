//! Probit expressed in primitives for static graph providers.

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

pub trait Builder {
    type Value;
    type Error;

    fn constant(&mut self, value: f32) -> Result<Self::Value, Self::Error>;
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
    macro_rules! op {
        ($kind:ident, $x:expr, $y:expr) => {
            b.binary(Binary::$kind, &$x, &$y)?
        };
    }

    let zero = b.constant(0.0)?;
    let half = b.constant(0.5)?;
    let one = b.constant(1.0)?;
    let two = b.constant(2.0)?;
    let positive = b.binary(Binary::Less, &zero, probability)?;
    let below_one = b.binary(Binary::Less, probability, &one)?;
    let positive_p = b.select(&positive, probability, &half)?;
    let p = b.select(&below_one, &positive_p, &half)?;

    let twice = op!(Mul, two, p);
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
    let tiny = op!(Less, p, tail_scale_limit);
    let four = b.constant(4.0)?;
    let scale = b.constant(16_384.0)?;
    let log_scale_over_four = b.constant(4096.0f32.ln())?;
    let scale = b.select(&tiny, &scale, &four)?;
    let correction = b.select(&tiny, &log_scale_over_four, &zero)?;
    let complement_p = op!(Sub, one, p);
    let scaled_p = op!(Mul, scale, p);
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
    let quantile = b.select(&near_center, &center, &outer)?;

    let nan = b.constant(f32::NAN)?;
    let neg_inf = b.constant(f32::NEG_INFINITY)?;
    let inf = b.constant(f32::INFINITY)?;
    let valid_lower = b.select(&positive, &quantile, &nan)?;
    let valid = b.select(&below_one, &valid_lower, &nan)?;
    let at_zero = b.binary(Binary::Equal, probability, &zero)?;
    let at_one = b.binary(Binary::Equal, probability, &one)?;
    let with_zero = b.select(&at_zero, &neg_inf, &valid)?;
    b.select(&at_one, &inf, &with_zero)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Half;

    impl Builder for Half {
        type Value = half::f16;
        type Error = std::convert::Infallible;

        fn constant(&mut self, value: f32) -> Result<Self::Value, Self::Error> {
            Ok(half::f16::from_f32(value))
        }

        fn unary(&mut self, op: Unary, value: &Self::Value) -> Result<Self::Value, Self::Error> {
            self.constant(match op {
                Unary::Log => value.to_f32().ln(),
                Unary::Sqrt => value.to_f32().sqrt(),
            })
        }

        fn binary(
            &mut self,
            op: Binary,
            x: &Self::Value,
            y: &Self::Value,
        ) -> Result<Self::Value, Self::Error> {
            let (x, y) = (x.to_f32(), y.to_f32());
            self.constant(match op {
                Binary::Add => x + y,
                Binary::Sub => x - y,
                Binary::Mul => x * y,
                Binary::Div => x / y,
                Binary::Less => f32::from(u8::from(x < y)),
                Binary::Equal => f32::from(u8::from(x == y)),
            })
        }

        fn select(
            &mut self,
            condition: &Self::Value,
            yes: &Self::Value,
            no: &Self::Value,
        ) -> Result<Self::Value, Self::Error> {
            Ok(if condition.to_f32() != 0.0 { *yes } else { *no })
        }
    }

    #[test]
    fn half_plan_keeps_endpoints_and_matches_reference_across_interior() {
        let run = |p| lower(&mut Half, &p).unwrap().to_f64();
        assert_eq!(run(half::f16::ZERO), f64::NEG_INFINITY);
        assert_eq!(run(half::f16::ONE), f64::INFINITY);
        assert!(run(half::f16::NAN).is_nan());
        assert!(run(half::f16::from_f32(-0.25)).is_nan());
        for bits in 1..half::f16::ONE.to_bits() {
            let p = half::f16::from_bits(bits);
            let expected = crate::score_transform::probit(p.to_f64());
            let got = run(p);
            assert!(
                (got - expected).abs() <= expected.abs() * 0.01 + 1e-7,
                "{p}: got {got}, expected {expected}"
            );
        }
    }
}
