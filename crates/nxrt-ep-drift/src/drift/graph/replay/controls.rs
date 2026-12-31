//! Check the original graph before discarding it for independent wire replay.
//! Pin each expected control so a missing dispatch cannot shrink the matrix.
use super::*;
use crate::fusion::Rules;
use nxrt_optimizer::ablation::{Ablation, Fusion};

fn controls(call: &str) -> Vec<(Fusion, usize)> {
    let rule = match call {
        "AffineProjection" | "AffineEmbedding" => Rules::DriftAffineDecode,
        "ConvChannelParts" => Rules::DriftConvChannelParts,
        "ConvInputPrefix" => Rules::DriftConvInputPrefix,
        "Filter" => Rules::DriftChannelsLastFilter,
        "GroupSwish" => Rules::DriftGroupSwish,
        "LinearAttention" => {
            return vec![
                (Rules::DriftConvLa, 1),
                (Rules::DriftConvNorm, 1),
                (Rules::DriftL2Square, 2),
                (Rules::DriftLaGatedRms, 1),
            ];
        }
        "NormalizedRouter" => Rules::DriftRouter,
        "PackedRhsScores" => Rules::DriftPackedRhsMatMul,
        "ResizeConv" => Rules::DriftResizeConv,
        "RoutedExpert" => Rules::DriftRouterGrouped,
        "SharedDown" => Rules::DriftGroupedSharedDown,
        "SparseAttention" => {
            return vec![(Rules::DriftSparseIndices, 1), (Rules::IndexVisibility, 1)];
        }
        "StreamProjectionSlices" => Rules::StreamProjectionSlices,
        "StreamTail" => Rules::DriftStreamTail,
        "TokenMajorConv" => Rules::DriftTokenMajorConv,
        "Writeback" => Rules::DriftWritebackRms,
        _ => panic!("declare source controls for {call}"),
    };
    vec![(rule, 1)]
}

mod timing;
use timing::Trial;

pub(super) fn compare(
    g: &Graph,
    call: &str,
    arm: &str,
    expected: &[Vec<f32>],
    actual: &[Vec<f32>],
) {
    assert_eq!(expected.len(), actual.len());
    for (port, (x, y)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(x.len(), y.len());
        if g.value(g.outputs()[port]).dtype() == DataType::Int64 {
            assert_eq!(call, "NormalizedRouter");
            assert!(x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()));
            continue;
        }
        assert_eq!(g.value(g.outputs()[port]).dtype(), DataType::Float32);
        for (i, (&a, &b)) in x.iter().zip(y).enumerate() {
            if call == "PackedRhsScores" && a == f32::NEG_INFINITY {
                assert_eq!(b, a, "{call} {arm} mask at {i}");
                continue;
            }
            let matches = match call {
                "RoutedExpert" => a.to_bits() == b.to_bits(),
                "PackedRhsScores" | "SharedDown" => (a - b).abs() < 1e-4,
                "StreamTail" => (a - b).abs() < 1e-5,
                _ => (a - b).abs() <= 1e-5 * (1. + a.abs()),
            };
            assert!(
                a.is_finite() && b.is_finite() && matches,
                "{call} {arm} output {port}[{i}] {a} vs {b}"
            );
        }
    }
}

pub(super) fn check(
    api: &Api,
    g: &Graph,
    call: &str,
    limit: usize,
    feeds: &[&[u8]],
) -> anyhow::Result<Option<Vec<Vec<f32>>>> {
    let runs = timing::runs();
    let run = |disabled: Option<Fusion>| -> anyhow::Result<_> {
        let policy = Ablation::default()
            .with_registry(Rules::RULES)
            .without_exact(disabled)
            .observed();
        let mut api = api.clone();
        api.ablation = policy.clone();
        let device = Device::open_device(api, 0)?;
        let trial = Trial::compile(&device, g, limit, feeds, call)?;
        assert_eq!(policy.partitions().len(), 1, "{call}");
        Ok((policy, trial))
    };
    let (on, mut active) = run(None)?;
    let expected = active.as_ref().map(|t| t.results().to_vec());
    for (rule, hits) in controls(call) {
        let (off, mut disabled) = run(Some(rule.clone()))?;
        let a = on.snapshot().remove(&rule).unwrap_or_default();
        let b = off.snapshot().remove(&rule).unwrap_or_default();
        let proposals = if rule.descriptor().2 == "private" {
            0
        } else {
            hits
        };
        assert_eq!(
            (a.attempts, a.proposals, a.changed, a.skipped),
            (hits, proposals, hits, 0),
            "{call} {:?}",
            rule.key()
        );
        if rule == Rules::DriftAffineDecode {
            assert_eq!(
                (b.attempts, b.proposals, b.changed, b.skipped),
                (hits, hits, hits, 0)
            );
            assert_eq!(on.partitions(), off.partitions());
        } else {
            assert_eq!(
                (b.attempts, b.proposals, b.changed, b.skipped),
                (0, proposals, 0, hits),
                "{call} {:?}",
                rule.key()
            );
            assert_ne!(on.partitions(), off.partitions(), "{call} {:?}", rule.key());
        }
        if let Some(values) = &expected {
            let active = active.as_mut().unwrap();
            let disabled = disabled.as_mut().unwrap();
            compare(g, call, rule.key().1, values, disabled.results());
            if let Some(runs) = runs {
                timing::measure(g, call, rule.key().1, values, runs, active, Some(disabled))?;
            }
        }
    }
    Ok(expected)
}

pub(super) fn reload(
    device: &Device,
    g: &Graph,
    call: &str,
    limit: usize,
    feeds: &[&[u8]],
    baseline: Option<Vec<Vec<f32>>>,
) -> anyhow::Result<()> {
    let trial = Trial::compile(device, g, limit, feeds, call)?;
    if let Some(values) = baseline {
        let mut trial = trial.unwrap();
        compare(g, call, "reload", &values, trial.results());
        if let Some(runs) = timing::runs() {
            timing::measure(g, call, "reload", &values, runs, &mut trial, None)?;
        }
    }
    Ok(())
}
