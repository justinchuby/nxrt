use super::*;

#[test]
fn shared_activation_validator_covers_every_activation_fusion_pair() {
    for activation in ["relu", "gelu", "silu", "swiglu", "identity"] {
        validate_moe_activation_attributes(activation, 0, 1.0, 0.0, f32::MAX)
            .unwrap_or_else(|error| panic!("{activation}/fusion=0 rejected: {error}"));
        for fusion in [1, 2] {
            let result = validate_moe_activation_attributes(activation, fusion, 1.0, 0.0, f32::MAX);
            assert_eq!(
                result.is_ok(),
                activation == "swiglu",
                "activation={activation} fusion={fusion}: {result:?}"
            );
        }
    }
    assert!(validate_moe_activation_attributes("unknown", 0, 1.0, 0.0, f32::MAX).is_err());
    for fusion in [-1, 3] {
        assert!(validate_moe_activation_attributes("swiglu", fusion, 1.0, 0.0, 1.0).is_err());
    }
}

#[test]
fn shared_activation_validator_rejects_every_non_finite_or_non_positive_value() {
    for (name, alpha, beta, limit) in [
        ("activation_alpha NaN", f32::NAN, 0.0, 1.0),
        ("activation_alpha +Inf", f32::INFINITY, 0.0, 1.0),
        ("activation_alpha -Inf", f32::NEG_INFINITY, 0.0, 1.0),
        ("activation_beta NaN", 1.0, f32::NAN, 1.0),
        ("activation_beta +Inf", 1.0, f32::INFINITY, 1.0),
        ("activation_beta -Inf", 1.0, f32::NEG_INFINITY, 1.0),
        ("swiglu_limit NaN", 1.0, 0.0, f32::NAN),
        ("swiglu_limit +Inf", 1.0, 0.0, f32::INFINITY),
        ("swiglu_limit -Inf", 1.0, 0.0, f32::NEG_INFINITY),
        ("swiglu_limit zero", 1.0, 0.0, 0.0),
        ("swiglu_limit negative", 1.0, 0.0, -1.0),
    ] {
        assert!(
            validate_moe_activation_attributes("swiglu", 1, alpha, beta, limit).is_err(),
            "{name} must fail closed"
        );
    }
}
