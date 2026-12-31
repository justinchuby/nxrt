//! Exercise provider lists on immutable fixtures. Proposals never count as
//! applied rewrites, even if their wire forms pass independent admission.
use super::{DOMAIN, Graph, Profile};
use crate::{cache_attention, fusion::Rules, recurrent_region, residual_rms, rotary_phase, swiglu};
use nxrt_ir::graph_rewrite::DeviceClosedReplacement;
use nxrt_optimizer::ablation::{Ablation, Fusion};
use std::collections::BTreeSet;

const PROFILES: [Profile; 4] = [
    Profile::Disabled,
    Profile::HipRtc,
    Profile::Masked,
    Profile::Aggregate,
];

#[test]
fn device_profiles_cover_exactly_the_private_catalog() {
    use Profile::*;
    for aggregate in [false, true] {
        for masked in [false, true] {
            for hip in [false, true] {
                assert_eq!(Profile::select(true, aggregate, masked, hip), Disabled);
                let expected = match (aggregate, masked, hip) {
                    (true, _, _) => Aggregate,
                    (_, true, _) => Masked,
                    (_, _, true) => HipRtc,
                    _ => Disabled,
                };
                assert_eq!(Profile::select(false, aggregate, masked, hip), expected);
            }
        }
    }
    let mut emitted = BTreeSet::new();
    for (profile, count) in PROFILES.into_iter().zip([0, 4, 1, 6]) {
        let passes = profile.passes();
        let names = passes.iter().map(|p| p.name()).collect::<BTreeSet<_>>();
        assert_eq!(passes.len(), count);
        assert_eq!(names.len(), count);
        emitted.extend(names.into_iter().map(str::to_owned));
    }
    let declared = Rules::RULES
        .iter()
        .filter(|r| r.descriptor().2 == "private")
        .map(|r| r.key().1.to_owned())
        .collect::<BTreeSet<_>>();
    assert_eq!(emitted, declared);
    assert!(!Rules::MigraphxCompiler.optional());
}

pub(crate) fn check_ablation(graph: &Graph, rule: Fusion, expected: usize) {
    let mut found = false;
    for profile in PROFILES {
        let on = Ablation::default().observed().with_registry(Rules::RULES);
        let off = on.staged().without_exact([rule.clone()]);
        let baseline = profile.controlled(&on);
        let present = baseline.iter().any(|p| p.name() == rule.key().1);
        let disabled = profile.controlled(&off);
        let mut remaining = disabled.iter();
        // Replay the whole ordered profile. The Q8 FFN contract also
        // needs the residual calls emitted before the paired projection.
        let mut accepted = Vec::new();
        let mut claimed = BTreeSet::new();
        for pass in baseline {
            let proposals = pass.closed_device_replacements(graph).unwrap();
            if pass.name() == rule.key().1 {
                assert_eq!(proposals.len(), expected, "{profile:?}");

                found = true;
            } else {
                let other = remaining.next().unwrap();
                assert_eq!(pass.name(), other.name());
                let alternate = other.closed_device_replacements(graph).unwrap();
                assert_eq!(proposals.len(), alternate.len());
                for (a, b) in proposals.iter().zip(alternate) {
                    assert_eq!(a.region.source_nodes, b.region.source_nodes);
                    assert_eq!(a.region.replacement.op_type, b.region.replacement.op_type);
                    assert_eq!(a.region.replacement.inputs(), b.region.replacement.inputs());
                    assert_eq!(
                        a.region.replacement.outputs(),
                        b.region.replacement.outputs()
                    );
                }
            }
            for proposal in proposals {
                let members = &proposal.region.source_nodes;
                if members.iter().any(|id| claimed.contains(id)) {
                    assert_ne!(pass.name(), rule.key().1, "target was shadowed");
                    continue;
                }
                claimed.extend(members.iter().copied());
                accepted.push(proposal);
            }
        }
        if present {
            check_wire(graph.clone(), accepted);
        }
        assert!(remaining.next().is_none());
        for (policy, enabled) in [(&on, true), (&off, false)] {
            let report = policy.snapshot();
            assert!(report.values().all(|c| c.changed == 0));
            if present {
                let c = &report[&rule];
                assert_eq!(
                    (c.proposals, c.skipped),
                    (expected * usize::from(enabled), usize::from(!enabled))
                );
            } else {
                assert!(!report.contains_key(&rule));
            }
        }
    }
    assert!(found);
}

fn check_wire(mut g: Graph, proposals: Vec<DeviceClosedReplacement>) {
    let count = proposals.len();
    let groups = proposals
        .into_iter()
        .map(|p| (p.region.source_nodes, p.region.replacement))
        .collect();
    g.ensure_opset_import(DOMAIN, 1);
    g.replace_node_groups(groups, &g.outputs().iter().copied().collect());
    for (i, id) in g
        .values()
        .keys()
        .collect::<Vec<_>>()
        .into_iter()
        .enumerate()
    {
        g.value_mut(id).set_name(Some(format!("v{i}")));
    }
    g.validate().unwrap();
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap();
    drop(g);
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
    let mut observed = 0;
    for node in graph.nodes().values().filter(|n| n.domain() == DOMAIN) {
        assert!(!node.has_runtime_artifact());
        let v = graph.effective_opset(node).unwrap();
        assert_eq!(v, 1);
        if cache_attention::is_mask_conversion(node) {
            cache_attention::check_conversion(&graph, node, v).unwrap();
        } else if cache_attention::matches(node) {
            cache_attention::check_node(&graph, node, v).unwrap();
        } else if recurrent_region::paired_q8::matches(node) {
            recurrent_region::paired_q8::check(&graph, node, v).unwrap();
        } else if recurrent_region::matches(node) {
            recurrent_region::spec(&graph, node, v).unwrap();
        } else if residual_rms::matches(node) {
            residual_rms::check_node(&graph, node, v).unwrap();
        } else if rotary_phase::matches(node) {
            rotary_phase::check_node(&graph, node, v).unwrap();
        } else {
            assert!(swiglu::matches(node));
            swiglu::check_node(&graph, node, v).unwrap();
        }
        observed += 1;
    }
    assert_eq!(observed, count);
}
