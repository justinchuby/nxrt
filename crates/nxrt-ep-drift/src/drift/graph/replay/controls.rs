//! Check the original graph before discarding it for independent wire replay.
//! Pin each expected control so a missing dispatch cannot shrink the matrix.
use super::*;
use crate::fusion::Rules;
use nxrt_optimizer::ablation::{Ablation, Fusion};

fn controls(call: &str) -> Vec<(Fusion, usize)> {
    let rule = match call {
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
        "PaddedTopK" => Rules::DriftPaddedTopK,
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
        if call == "PaddedTopK" {
            assert!(
                x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{call} {arm} port {port}"
            );
            continue;
        }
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

fn observed(api: &Api, disabled: Option<Fusion>) -> anyhow::Result<(Ablation, Device)> {
    let policy = Ablation::default()
        .with_registry(Rules::RULES)
        .without_exact(disabled)
        .observed();
    let mut api = api.clone();
    api.ablation = policy.clone();
    Ok((policy, Device::open_device(api, 0)?))
}

pub(super) fn required(
    api: &Api,
    g: &Graph,
    run: &mut impl FnMut(Device, &Graph, &str) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let rule = Rules::DriftAffineDecode;
    assert_eq!(rule.descriptor().2, "required");
    let mut check = |name, disabled| -> anyhow::Result<_> {
        let (policy, device) = observed(api, disabled)?;
        run(device, g, name)?;
        let a = policy
            .snapshot()
            .remove(&rule)
            .expect("required affine dispatch");
        assert_eq!(
            (a.attempts, a.proposals, a.changed, a.skipped),
            (1, 1, 1, 0),
            "{name}"
        );
        assert_eq!(policy.partitions().len(), 1);
        Ok(policy.partitions())
    };
    let on = check("enabled", None)?;
    let requested = check("requested-off", Some(rule.clone()))?;
    assert_eq!(on, requested);
    Ok(())
}

pub(super) fn check(
    api: &Api,
    g: &Graph,
    call: &str,
    limit: usize,
    feeds: &[&[u8]],
) -> anyhow::Result<Vec<Vec<f32>>> {
    let runs = super::runs();
    let run = |disabled: Option<Fusion>| -> anyhow::Result<_> {
        let (policy, device) = observed(api, disabled)?;
        let trial = Trial::compile(&device, g, limit, feeds)?;
        assert_eq!(policy.partitions().len(), 1, "{call}");
        Ok((policy, trial))
    };
    let (on, mut active) = run(None)?;
    let expected = active.results().to_vec();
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
        assert_eq!(
            (b.attempts, b.proposals, b.changed, b.skipped),
            (0, proposals, 0, hits),
            "{call} {:?}",
            rule.key()
        );
        assert_ne!(on.partitions(), off.partitions(), "{call} {:?}", rule.key());
        compare(g, call, rule.key().1, &expected, disabled.results());
        if let Some(runs) = runs {
            timing::measure(
                g,
                call,
                rule.key().1,
                &expected,
                runs,
                &mut active,
                Some(&mut disabled),
            )?;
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
    values: Vec<Vec<f32>>,
) -> anyhow::Result<()> {
    let mut trial = Trial::compile(device, g, limit, feeds)?;
    compare(g, call, "reload", &values, trial.results());
    if call == "Writeback" {
        let rule = Rules::DriftWritebackRms;
        for (bytes, disable) in [(0, false), (15, false), (16, false), (16, true)] {
            let mut api = device.api().clone();
            api.test_workgroup_limit = bytes;
            let (report, limited) = observed(&api, disable.then(|| rule.clone()))?;
            let probe = Trial::compile(&limited, g, limit, feeds)?;
            compare(g, call, "reload-writeback", &values, probe.results());
            let counts = report.snapshot().remove(&rule).unwrap_or_default();
            assert_eq!(
                (counts.changed, counts.skipped),
                (usize::from(bytes >= 16 && !disable), usize::from(disable))
            );
        }
    }
    if let Some(runs) = super::runs() {
        timing::measure(g, call, "reload", &values, runs, &mut trial, None)?;
    }
    Ok(())
}
