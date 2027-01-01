//! Exercise provider lists on immutable fixtures. Proposals never count as
//! applied rewrites, even if their wire forms pass independent admission.
use super::{DOMAIN, Graph, Profile};
use crate::{cache_attention, fusion::Rules, recurrent_region, residual_rms, rotary_phase, swiglu};
use nxrt_ir::{ValueId, graph_rewrite::DeviceClosedReplacement};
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
    check_profile_ablation(graph, rule, |_| expected);
}

pub(crate) fn check_profile_ablation(
    graph: &Graph,
    rule: Fusion,
    expected: impl Fn(Profile) -> usize,
) {
    let mut found = false;
    for profile in PROFILES {
        let expected = expected(profile);
        let on = Ablation::default().observed().with_registry(Rules::RULES);
        let off = on.staged().without_exact([rule.clone()]);
        let baseline = profile.controlled(&on);
        let present = baseline.iter().any(|p| p.name() == rule.key().1);
        let disabled = profile.controlled(&off);
        let mut remaining = disabled.iter();
        // Replay the whole ordered profile. The Q8 FFN contract also
        // needs the residual calls emitted before the paired projection.
        let mut active = Vec::new();
        let mut control = Vec::new();
        for pass in baseline {
            let proposals = pass.closed_device_replacements(graph).unwrap();
            if pass.name() == rule.key().1 {
                assert_eq!(proposals.len(), expected, "{profile:?}");

                found |= expected > 0;
            } else {
                let other = remaining.next().unwrap();
                assert_eq!(pass.name(), other.name());
                let alternate = other.closed_device_replacements(graph).unwrap();
                assert_eq!(proposals.len(), alternate.len());
                for (a, b) in proposals.iter().zip(&alternate) {
                    assert_eq!(a.packed_members, b.packed_members);
                    assert_eq!(a.region.source_nodes, b.region.source_nodes);
                    assert_eq!(a.region.replacement.op_type, b.region.replacement.op_type);
                    assert_eq!(a.region.replacement.inputs(), b.region.replacement.inputs());
                    assert_eq!(
                        a.region.replacement.outputs(),
                        b.region.replacement.outputs()
                    );
                }
                control.extend(alternate);
            }
            active.extend(
                proposals
                    .into_iter()
                    .map(|p| (p, pass.name() == rule.key().1)),
            );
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
        if present {
            // Disabling one rule can expose a later candidate. Resolve
            // ownership independently, then decode both serialized plans.
            drop((disabled, on, off));
            let enabled_plan = check_wire(graph.clone(), profile, active);
            let disabled_plan = check_wire(
                graph.clone(),
                profile,
                control.into_iter().map(|p| (p, false)),
            );
            assert_eq!(
                enabled_plan != disabled_plan,
                expected != 0,
                "{profile:?} {rule:?}"
            );
        }
    }
    assert!(found);
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Call {
    op: String,
    inputs: Vec<Option<String>>,
    outputs: Vec<Option<String>>,
}

// Compare names rather than arena IDs. Keep repeated and absent slots.
fn signature(g: &Graph) -> Vec<Call> {
    let name = |v: &Option<ValueId>| v.map(|id| g.value(id).name.clone().unwrap());
    let mut calls = g
        .nodes()
        .values()
        .filter(|n| n.domain() == DOMAIN)
        .map(|n| Call {
            op: n.op_type.clone(),
            inputs: n.inputs().iter().map(name).collect(),
            outputs: n.outputs().iter().map(name).collect(),
        })
        .collect::<Vec<_>>();
    calls.sort_unstable();
    calls
}

fn check_wire(
    mut g: Graph,
    profile: Profile,
    proposals: impl IntoIterator<Item = (DeviceClosedReplacement, bool)>,
) -> Vec<Call> {
    let mut claimed = BTreeSet::new();
    let mut groups = Vec::new();
    for (p, target) in proposals {
        let members = p.region.source_nodes;
        if members.iter().any(|id| claimed.contains(id)) {
            assert!(!target, "target was shadowed");
            continue;
        }
        claimed.extend(members.iter().copied());
        groups.push((members, p.region.replacement));
    }
    // Name the original values before either arm removes intermediates.
    for (i, id) in g
        .values()
        .keys()
        .collect::<Vec<_>>()
        .into_iter()
        .enumerate()
    {
        g.value_mut(id).set_name(Some(format!("v{i}")));
    }
    let ports = |graph: &Graph| {
        let names = |ids: &[ValueId]| {
            ids.iter()
                .map(|&id| graph.value(id).name.clone().unwrap())
                .collect::<Vec<_>>()
        };
        (names(graph.inputs()), names(graph.outputs()))
    };
    let public = ports(&g);
    let count = groups.len();
    if count != 0 {
        g.ensure_opset_import(DOMAIN, 1);
        g.replace_node_groups(groups, &g.outputs().iter().copied().collect());
    }
    g.validate().unwrap();
    assert_eq!(ports(&g), public);
    let expected = signature(&g);
    assert_eq!(expected.len(), count);
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g)).unwrap();
    drop(g);
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default()).unwrap();
    drop(bytes);
    graph.validate().unwrap();
    assert_eq!(ports(&graph), public);
    let observed = signature(&graph);
    assert_eq!(observed, expected);
    for node in graph.nodes().values().filter(|n| n.domain() == DOMAIN) {
        assert!(!node.has_runtime_artifact());
        let v = graph.effective_opset(node).unwrap();
        assert_eq!(v, 1);
        if cache_attention::is_mask_conversion(node) {
            assert!(cache_attention::eligible(profile, node));
            cache_attention::check_conversion(&graph, node, v).unwrap();
        } else if cache_attention::matches(node) {
            assert!(cache_attention::eligible(profile, node));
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
    }
    observed
}
