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

// The existing host adapter passes raw words to the backend. Rebuild each
// physical port from its logical slot and byte range on *each* compilation.
// In particular a disabled packed projection can use different bindings.
pub(super) fn execute(
    g: &Graph,
    exe: &Executable,
    status: &GraphIndexStatus,
    bindings: &[InputBinding],
    feeds: &[&[u8]],
) -> anyhow::Result<Vec<Vec<f32>>> {
    if feeds.is_empty() {
        assert!(
            g.inputs()
                .iter()
                .all(|&id| g.value(id).dtype() == DataType::Float32)
        );
    } else {
        assert_eq!(feeds.len(), g.inputs().len());
    }
    let mut data = bindings
        .iter()
        .map(|(slot, bytes)| {
            assert_eq!(bytes.start % 4, 0);
            assert_eq!(bytes.end % 4, 0);
            if feeds.is_empty() {
                (bytes.start / 4..bytes.end / 4)
                    .map(|i| (((i + slot * 3) % 19) as f32 - 9.) / 32.)
                    .collect::<Vec<_>>()
            } else {
                feeds[*slot][bytes.clone()]
                    .chunks_exact(4)
                    .map(|word| f32::from_ne_bytes(word.try_into().unwrap()))
                    .collect()
            }
        })
        .collect::<Vec<_>>();
    let first = data.len();
    assert_eq!(
        exe.outputs.len(),
        g.outputs().len() + usize::from(status.checked)
    );
    assert!(!exe.outputs.is_empty());
    data.extend(exe.outputs.iter().map(|t| vec![f32::NAN; t.bytes / 4]));
    let inputs = (0..first).collect::<Vec<_>>();
    let ids = (first..data.len()).collect::<Vec<_>>();
    crate::drift::tests::decoder_block::host_run(exe, &mut data, &inputs, &ids)?;
    // Checked gathers and expert routing append a private status word.
    // Apply the runtime validator before comparing any public result.
    if status.checked {
        assert!(status.tensor_scatter_inputs.is_empty());
        let flag = data.pop().unwrap();
        assert_eq!(flag.len(), 1);
        status.validate(&flag[0].to_ne_bytes(), &[])?;
    }
    Ok(data.split_off(first))
}

pub(super) fn compare(
    g: &Graph,
    call: &str,
    arm: &str,
    expected: &[Vec<f32>],
    actual: Vec<Vec<f32>>,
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
        for (i, (&a, b)) in x.iter().zip(y).enumerate() {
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
    let run = |disabled: Option<Fusion>| -> anyhow::Result<_> {
        let policy = Ablation::default()
            .with_registry(Rules::RULES)
            .without_exact(disabled)
            .observed();
        let mut api = api.clone();
        api.ablation = policy.clone();
        let device = Device::open_device(api, 0)?;
        let (exe, status, bindings, rows) =
            compile_graph(&|_| false, &device, g, limit, &[], None)?;
        assert_eq!(policy.partitions().len(), 1, "{call}");
        let outputs = if matches!(call, "AffineProjection" | "AffineEmbedding") {
            None
        } else {
            assert!(rows.is_empty());
            Some(execute(g, &exe, &status, &bindings, feeds)?)
        };
        Ok((policy, outputs))
    };
    let (on, expected) = run(None)?;
    for (rule, hits) in controls(call) {
        let (off, actual) = run(Some(rule.clone()))?;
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
            compare(g, call, rule.key().1, values, actual.unwrap());
        }
    }
    Ok(expected)
}
