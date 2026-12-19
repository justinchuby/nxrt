use nxrt_ir::ml_probit::{Binary, Builder, Selection, Unary};

/// The legacy Float32 score program, for probabilities proved to be interior.
pub(super) fn score<B: Builder>(
    builder: &mut B,
    probability: &B::Value,
) -> Result<Selection<B::Value>, B::Error> {
    macro_rules! op {
        ($kind:ident, $left:expr, $right:expr) => {
            builder.binary(Binary::$kind, &$left, &$right)?
        };
    }

    let zero = builder.constant(0.0)?;
    let one = builder.constant(1.0)?;
    let half = builder.constant(0.5)?;
    let two = builder.constant(2.0)?;
    let minus_one = builder.constant(-1.0)?;
    let sqrt_two = builder.constant(std::f32::consts::SQRT_2)?;
    let inverse_a = builder.constant(1.0 / 0.147f32)?;
    let center = builder.constant(2.0 / (std::f32::consts::PI * 0.147f32))?;
    let doubled = builder.binary(Binary::Mul, probability, &two)?;
    let z = op!(Sub, doubled, one);
    let negative = op!(Less, z, zero);
    let gap = op!(Sub, one, z);
    let complement = op!(Add, one, z);
    let product = op!(Mul, gap, complement);
    let log = builder.unary(Unary::Log, &product)?;
    let half_log = op!(Mul, half, log);
    let v = op!(Add, center, half_log);
    let vv = op!(Mul, v, v);
    let scaled_log = op!(Mul, inverse_a, log);
    let radicand = op!(Sub, vv, scaled_log);
    let root = builder.unary(Unary::Sqrt, &radicand)?;
    let candidate = op!(Sub, root, v);
    // At one the legacy subtraction is exactly zero; don't let approximated
    // Log or Sqrt perturb it.
    let at_unit = op!(Equal, product, one);
    let square = builder.select(&at_unit, &zero, &candidate)?;
    let magnitude = builder.unary(Unary::Sqrt, &square)?;
    let signed = op!(Mul, minus_one, magnitude);
    Ok(Selection {
        condition: negative,
        yes: op!(Mul, signed, sqrt_two),
        no: op!(Mul, magnitude, sqrt_two),
    })
}

/// Check the finite probability lattice against the same program that is
/// emitted above. Interior probability validation is performed separately.
pub(super) fn has_separate_scores(exponent: i32) -> bool {
    const MAX_LATTICE_BITS: i32 = 8;
    if !(-MAX_LATTICE_BITS..0).contains(&exponent) {
        return false;
    }
    let bins = 1u32 << (-exponent);
    let mut previous_upper = f32::NEG_INFINITY;
    for bin in 1..bins {
        let probability = Interval::point(bin as f32 / bins as f32);
        let Ok(selection) = score(&mut Intervals, &probability) else {
            return false;
        };
        let Ok(score) = Intervals.select(&selection.condition, &selection.yes, &selection.no)
        else {
            return false;
        };
        if score.lower <= previous_upper {
            return false;
        }
        previous_upper = score.upper;
    }
    true
}

#[derive(Clone, Copy)]
struct Interval {
    lower: f32,
    upper: f32,
}

impl Interval {
    fn new(lower: f32, upper: f32) -> Result<Self, ()> {
        if lower.is_finite() && upper.is_finite() && lower <= upper {
            Ok(Self { lower, upper })
        } else {
            Err(())
        }
    }

    fn point(value: f32) -> Self {
        Self {
            lower: value,
            upper: value,
        }
    }

    fn boolean(always: bool, possible: bool) -> Self {
        Self {
            lower: u8::from(always).into(),
            upper: u8::from(possible).into(),
        }
    }

    fn bounds(values: [f32; 4]) -> Result<Self, ()> {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(());
        }
        Self::new(
            values.into_iter().fold(f32::INFINITY, f32::min),
            values.into_iter().fold(f32::NEG_INFINITY, f32::max),
        )
    }
}

struct Intervals;

impl Builder for Intervals {
    type Value = Interval;
    type Error = ();

    fn constant(&mut self, value: f32) -> Result<Interval, ()> {
        Ok(Interval::point(value))
    }

    fn unary(&mut self, op: Unary, input: &Interval) -> Result<Interval, ()> {
        let (mut lower, mut upper) = match op {
            Unary::Log if input.lower > 0.0 => (input.lower.ln(), input.upper.ln()),
            Unary::Sqrt if input.lower >= 0.0 => (input.lower.sqrt(), input.upper.sqrt()),
            _ => return Err(()),
        };
        if matches!(op, Unary::Sqrt) && upper == 0.0 {
            // Sqrt of zero is exact.
            return Ok(Interval::point(0.0));
        }
        // Bound backend variation of the elementary functions before it can
        // be amplified by subtraction near the center.
        const PRIMITIVE_ULPS: usize = 8;
        for _ in 0..PRIMITIVE_ULPS {
            lower = lower.next_down();
            upper = upper.next_up();
        }
        Interval::new(lower, upper)
    }

    fn binary(&mut self, op: Binary, a: &Interval, b: &Interval) -> Result<Interval, ()> {
        match op {
            Binary::Add => Interval::new(a.lower + b.lower, a.upper + b.upper),
            Binary::Sub => Interval::new(a.lower - b.upper, a.upper - b.lower),
            Binary::Mul => Interval::bounds([
                a.lower * b.lower,
                a.lower * b.upper,
                a.upper * b.lower,
                a.upper * b.upper,
            ]),
            Binary::Div if b.lower > 0.0 || b.upper < 0.0 => Interval::bounds([
                a.lower / b.lower,
                a.lower / b.upper,
                a.upper / b.lower,
                a.upper / b.upper,
            ]),
            Binary::Div => Err(()),
            Binary::Less => Ok(Interval::boolean(a.upper < b.lower, a.lower < b.upper)),
            Binary::Equal => Ok(Interval::boolean(
                a.lower == a.upper && b.lower == b.upper && a.lower == b.lower,
                a.lower <= b.upper && b.lower <= a.upper,
            )),
        }
    }

    fn select(
        &mut self,
        condition: &Interval,
        yes: &Interval,
        no: &Interval,
    ) -> Result<Interval, ()> {
        match (condition.lower, condition.upper) {
            (1.0, 1.0) => Ok(*yes),
            (0.0, 0.0) => Ok(*no),
            _ => Interval::new(yes.lower.min(no.lower), yes.upper.max(no.upper)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probability_lattice_around_half_remains_ordered_after_bounded_rounding() {
        assert!(has_separate_scores(-8));
        assert!(!has_separate_scores(-25));
    }
}
