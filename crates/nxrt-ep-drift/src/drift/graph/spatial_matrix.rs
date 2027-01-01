//! Exercise the same public graphs as the plugin matrix on hosts without
//! Metal. Only preparation and planning run here. No shader is submitted.
use super::*;
use crate::fusion::Rules;
use nxrt_optimizer::ablation::{Ablation, Fusion};

fn planned(g: Graph, rule: &Fusion, enabled: bool, combined: bool) -> anyhow::Result<Vec<u8>> {
    let info = ffi::NxrtDriftDeviceInfo {
        capabilities: u64::from(ffi::NXRT_DRIFT_FFI_SUBGROUP_32 | ffi::NXRT_DRIFT_FFI_TENSOR_OPS),
        subgroup_width: 32,
        max_threads_per_group: 512,
        max_group_size: [512, 512, 64],
        max_buffer_arguments: 31,
        max_workgroup_bytes: 32768,
    };
    let mut api = Api::from_test_table(crate::drift::tests::test_table());
    api.ablation = Ablation::default()
        .with_registry(Rules::RULES)
        .without_exact((!enabled).then(|| rule.clone()))
        .observed();
    assert!(
        plan::lowered(&g, true)?.is_none(),
        "public source must reach discovery"
    );
    let source = prepare::prepare(&api, &info, true, &g)?;
    let plan = plan::discover(source.as_ref(), &info, true, &[], &api)?;
    let mut graph = plan.program.finish()?.into_owned();
    DeadNodeElimination.run(&mut graph, &PassContext::new())?;
    graph.validate().unwrap();
    let stats = api.ablation.snapshot();
    let check = |target: &Fusion, active: bool| {
        let c = &stats[target];
        let hit = usize::from(active);
        assert_eq!(
            (c.proposals, c.attempts, c.changed, c.skipped),
            (1, hit, hit, 1 - hit),
            "{:?}",
            target.key()
        );
    };
    check(rule, enabled);
    if combined {
        let sibling = if rule == &Rules::DriftConvInputPrefix {
            Rules::DriftConvChannelParts
        } else {
            Rules::DriftConvInputPrefix
        };
        check(&sibling, true);
    }
    Ok(nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))?)
}

fn public_ops(g: &Graph) -> Vec<String> {
    g.topological_order()
        .unwrap()
        .into_iter()
        .map(|id| g.node(id))
        .filter(|n| n.domain() != crate::drift::DRIFT_DOMAIN)
        .map(|n| n.op_type.clone())
        .collect()
}

fn outputs(g: &Graph) -> Vec<(Option<String>, DataType, Vec<usize>)> {
    g.outputs()
        .iter()
        .map(|&id| {
            let v = g.value(id);
            (v.name.clone(), v.dtype(), logical_shape(g, id).unwrap())
        })
        .collect()
}

#[test]
#[ignore = "requires scripts/check_drift_spatial_ablation.py --fixtures"]
fn planned_spatial_calls() -> anyhow::Result<()> {
    let root = std::env::var_os("NXRT_DRIFT_TEST_MODELS").expect("set NXRT_DRIFT_TEST_MODELS");
    let cases = [
        (Rules::DriftResizeConv, "ResizeConv", 10),
        (Rules::DriftGroupSwish, "GroupSwish", 6),
        (Rules::DriftChannelsLastFilter, "Filter", 2),
        (Rules::DriftConvInputPrefix, "ConvInputPrefix", 4),
        (Rules::DriftConvChannelParts, "ConvChannelParts", 4),
    ];
    let mut totals = [0; 5];
    for entry in std::fs::read_dir(root)? {
        let path = entry?.path();
        if path.extension().is_none_or(|s| s != "onnx") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let name = stem.split_once('-').unwrap().0;
        let (idx, (rule, call, _)) = cases
            .iter()
            .enumerate()
            .find(|(_, c)| c.0.key().1 == name)
            .ok_or_else(|| anyhow::anyhow!("unexpected fixture {path:?}"))?;
        let source = std::fs::read(&path)?;
        for enabled in [true, false] {
            // All planning data and the source IR die before re-import.
            let original = nxrt_loader::load_model_ir_bytes(&source, &Default::default())?;
            let original_outputs = outputs(&original);
            let original_ops = public_ops(&original);
            let combined = original_ops.iter().filter(|op| *op == "Slice").count() == 4;
            let bytes = planned(original, rule, enabled, combined)?;
            let g = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
            assert_eq!(outputs(&g), original_outputs, "{path:?}");
            let prefix = (*call == "ConvInputPrefix" && enabled)
                || (combined && *call == "ConvChannelParts");
            let parts = (*call == "ConvChannelParts" && enabled)
                || (combined && *call == "ConvInputPrefix");
            let expected = if parts {
                Some("ConvChannelParts")
            } else if prefix {
                Some("ConvInputPrefix")
            } else {
                enabled.then_some(*call)
            };
            let remaining = public_ops(&g);
            if enabled {
                assert!(remaining.is_empty(), "{path:?} retained {remaining:?}");
            } else if prefix {
                assert_eq!(
                    remaining,
                    ["Transpose", "Slice", "Slice", "Slice"],
                    "{path:?}"
                );
            } else if parts {
                assert_eq!(remaining, ["Slice", "Transpose"], "{path:?}");
            } else {
                assert_eq!(remaining, original_ops, "{path:?}");
            }
            let private = g
                .nodes()
                .values()
                .filter(|n| n.domain() == crate::drift::DRIFT_DOMAIN)
                .collect::<Vec<_>>();
            assert_eq!(
                private.len(),
                usize::from(expected.is_some()),
                "{path:?} enabled={enabled}"
            );
            if let Some(op) = expected {
                let n = private[0];
                assert_eq!(n.op_type, op, "{path:?}");
                match fixed::select(&g, n) {
                    Some(fixed::Kernel::Conv(conv)) => {
                        assert_eq!(conv.prefix, prefix, "{path:?}");
                        assert_eq!(conv.parts.is_some(), parts, "{path:?}");
                    }
                    Some(fixed::Kernel::Spatial(_)) => {}
                    _ => panic!("missing typed kernel for {path:?}"),
                }
            }
            if enabled {
                assert!(
                    plan::lowered(&g, true)?.is_some(),
                    "rediscovery required for {path:?}"
                );
            }
        }
        totals[idx] += 1;
    }
    assert_eq!(totals, cases.map(|(_, _, count)| count));
    Ok(())
}
