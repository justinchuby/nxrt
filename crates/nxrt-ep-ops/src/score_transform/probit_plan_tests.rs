use nxrt_ir::ml_probit::{self, Binary, Builder, Unary};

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
    let run = |p| ml_probit::lower(&mut Half, &p).unwrap().to_f64();
    assert_eq!(run(half::f16::ZERO), f64::NEG_INFINITY);
    assert_eq!(run(half::f16::ONE), f64::INFINITY);
    assert!(run(half::f16::NAN).is_nan());
    assert!(run(half::f16::from_f32(-0.25)).is_nan());
    for bits in 1..half::f16::ONE.to_bits() {
        let p = half::f16::from_bits(bits);
        let expected = super::probit(p.to_f64());
        let got = run(p);
        assert!(
            (got - expected).abs() <= expected.abs() * 0.01 + 1e-7,
            "{p}: got {got}, expected {expected}"
        );
    }
}
