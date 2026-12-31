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

pub(super) fn check(api: &Api, g: &Graph, call: &str, limit: usize) -> anyhow::Result<()> {
    let run = |disabled: Option<Fusion>| -> anyhow::Result<_> {
        let policy = Ablation::default()
            .with_registry(Rules::RULES)
            .without_exact(disabled)
            .observed();
        let mut api = api.clone();
        api.ablation = policy.clone();
        let device = Device::open_device(api, 0)?;
        let (exe, _, bindings, rows) = compile_graph(&|_| false, &device, g, limit, &[], None)?;
        assert_eq!(policy.partitions().len(), 1, "{call}");
        // Keep numerical coverage explicit so a changed fixture cannot
        // silently switch to a plan-only check. The router returns INT64
        // indices as pairs of raw words in the host test adapter.
        let mut outputs = vec![];
        if matches!(
            call,
            "ConvChannelParts"
                | "ConvInputPrefix"
                | "Filter"
                | "GroupSwish"
                | "LinearAttention"
                | "NormalizedRouter"
                | "ResizeConv"
                | "StreamProjectionSlices"
                | "TokenMajorConv"
                | "Writeback"
        ) {
            assert!(
                g.inputs()
                    .iter()
                    .all(|&id| g.value(id).dtype() == DataType::Float32)
            );
            assert!(rows.is_empty());
            let mut data = bindings
                .iter()
                .map(|(slot, bytes)| {
                    assert_eq!(bytes.start % 4, 0);
                    assert_eq!(bytes.end % 4, 0);
                    (bytes.start / 4..bytes.end / 4)
                        .map(|i| (((i + slot * 3) % 19) as f32 - 9.) / 32.)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let first = data.len();
            assert_eq!(exe.outputs.len(), g.outputs().len(), "{call}");
            data.extend(exe.outputs.iter().map(|t| vec![f32::NAN; t.bytes / 4]));
            let inputs = (0..first).collect::<Vec<_>>();
            let ids = (first..data.len()).collect::<Vec<_>>();
            crate::drift::tests::decoder_block::host_run(&exe, &mut data, &inputs, &ids)?;
            outputs = data.split_off(first);
            assert!(!outputs.is_empty());
        }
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
                assert!(
                    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-5 * (1. + a.abs()),
                    "{call} {:?} output {port}[{i}] {a} vs {b}",
                    rule.key()
                );
            }
        }
    }
    Ok(())
}
