//! Session-level control for an inline-weight, single-output fixture.
//! The provider factory receives only the policy, never the source graph.
use nxrt_ep_api::ExecutionProvider;
use nxrt_ir::Graph;
use nxrt_optimizer::ablation::Ablation;
use nxrt_session::InferenceSession;
use std::{path::Path, sync::Arc};

pub fn build(graph: Graph, ep: Arc<dyn ExecutionProvider>) -> InferenceSession {
    let session = InferenceSession::from_graph_with_provider(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        Path::new("."),
        ep,
        None,
    )
    .expect("cannot run the requested plan without fallback, check EP kernel coverage");
    assert!(
        session.execution_provider_fallback_report().is_none(),
        "fallback invalidates the comparison"
    );
    session
}

pub fn pair(
    graph: Graph,
    provider: &impl Fn(Ablation) -> Arc<dyn ExecutionProvider>,
    disabled: Ablation,
    unfused: &str,
    fused: &str,
    expect_fusion: bool,
) -> (InferenceSession, InferenceSession) {
    // An explicit unpack uses floating activations. Changing the activation
    // arithmetic at the same time would invalidate a packed comparison.
    assert!(
        nxrt_ir::packed_arithmetic::ArithmeticPreference::from_model_metadata(
            &graph.model_metadata_props
        )
        .expect("invalid packed arithmetic")
        .is_float32(),
        "explicit decode cannot reproduce quantized activation arithmetic"
    );
    let baseline_ep = provider(disabled);
    let candidate_ep = provider(Ablation::default());
    assert_eq!(baseline_ep.name(), candidate_ep.name());
    assert_eq!(baseline_ep.device_id(), candidate_ep.device_id());
    let baseline = build(graph.clone(), baseline_ep);
    let candidate = build(graph, candidate_ep);
    let plan = |s: &InferenceSession| {
        let g = s.graph();
        g.topological_order()
            .unwrap()
            .into_iter()
            .map(|id| {
                let node = g.node(id);
                (node.domain().to_owned(), node.op_type.clone())
            })
            .collect::<Vec<_>>()
    };
    let a = plan(&baseline);
    let b = plan(&candidate);
    println!("baseline_plan={a:?} candidate_plan={b:?}");
    for (ops, selected) in [(&a, false), (&b, expect_fusion)] {
        for (name, expected) in [(fused, selected), (unfused, !selected)] {
            assert_eq!(
                ops.iter().filter(|(_, op)| op == name).count(),
                usize::from(expected),
                "unexpected {name} count in {ops:?}, refusing invalid comparison"
            );
        }
    }
    if !expect_fusion {
        assert_eq!(a, b, "A/A control plans diverged");
    }
    (baseline, candidate)
}
