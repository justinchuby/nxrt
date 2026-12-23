use super::*;
use nxrt_ep_cpu::CpuExecutionProvider;
use nxrt_ir::{ValueId, state::ConvChainPlan};
use nxrt_session::state::{ConvChain, ConvChainState};

const WEIGHT_BYTES: usize = CHANNELS * 3 * 4;
const STAGING: usize = CHANNELS * (2 * CHUNK + 2 + 4) * 4;

fn pairs(g: &Graph) -> [[ValueId; 2]; 2] {
    [1, 2].map(|i| [g.inputs()[i], g.outputs()[i]])
}

fn compile(g: &Graph, group: &SharedWeightGroup) -> ConvChain {
    let plan = ConvChainPlan::probe(g, &pairs(g)).unwrap();
    let cpu = CpuExecutionProvider::new().unwrap();
    let selected =
        ConvChain::select(plan, &[&cpu], &WeightStore::new(), group, WEIGHT_BYTES).unwrap();
    let chain = selected.program.unwrap();
    assert_eq!(chain.programs().len(), 2);
    chain
}

fn check(state: &ConvChainState, reference: &Reference) {
    assert_eq!(state.histories()[0], reference.raw.as_flattened());
    assert_eq!(state.histories()[1], reference.filtered.as_flattened());
}

#[test]
fn sibling_chains_share_taps_and_publish_only_the_accepted_samples() {
    let group = SharedWeightGroup::new("audio");
    let short = compile(&graph(1), &group);
    let long = compile(&graph(CHUNK), &group);
    let stats = group.stats();
    assert_eq!(stats.active_sessions, 2);
    assert_eq!(stats.unique_weights, 1);
    assert_eq!(stats.ep_weight_artifacts, 1);
    let id = group.shared_weight_ids()[0];
    assert_eq!(group.weight_record(id).unwrap().ref_count, 2);
    let mut reference = Reference::default();
    let initial = short
        .initial(empty().map(|t| t.to_vec_f32()).into())
        .unwrap();
    let head = StateHandle::new(initial);
    let x = chunk(1, 0);
    let ticket = head.reserve(&head.version().unwrap()).unwrap();
    let step = short
        .stage(ticket.base().get(), &x.to_vec_f32(), 1, STAGING)
        .unwrap();
    assert_eq!(step.signal, reference.apply(&x));
    let prefix = ticket.publish_pinned(step.state).unwrap();
    let branch = prefix.fork();
    let original = reference.clone();
    drop(short);
    assert_eq!(group.weight_record(id).unwrap().ref_count, 1);
    let x = chunk(CHUNK, 1);
    let data = x.to_vec_f32();
    assert!(long.stage(prefix.get(), &data, CHUNK, STAGING - 1).is_err());
    let t = head.reserve(prefix.version()).unwrap();
    let full = long.stage(t.base().get(), &data, CHUNK, STAGING).unwrap();
    let mut uninterrupted = original.clone();
    assert_eq!(full.signal, uninterrupted.apply(&x));
    check(&full.state, &uninterrupted);
    t.cancellation().cancel();
    assert_eq!(t.publish(full.state).unwrap_err(), StateConflict::Cancelled);
    check(head.pin().unwrap().get(), &original);

    for cut in [0, 1, 3, CHUNK - 1] {
        let step = long.stage(prefix.get(), &data, cut, STAGING).unwrap();
        let mut expected = original.clone();
        if cut > 0 {
            let accepted: Vec<_> = data
                .chunks_exact(CHUNK)
                .flat_map(|r| &r[..cut])
                .copied()
                .collect();
            assert_eq!(
                step.signal,
                expected.apply(&float(&[1, CHANNELS, cut], &accepted))
            );
        } else {
            assert!(step.signal.is_empty());
        }
        check(&step.state, &expected);
        if cut == 3 {
            head.reserve(prefix.version())
                .unwrap()
                .publish(step.state)
                .unwrap();
            reference = expected;
        }
    }
    check(branch.pin().unwrap().get(), &original);
    let committed = head.pin().unwrap();
    check(committed.get(), &reference);
    drop(long);
    assert_eq!(group.stats().ep_weight_artifacts, 0);
    assert_eq!(group.stats().unique_weights, 0);
    // The pinned histories survive every executable, including their weights.
    let reloaded = compile(&graph(1), &group);
    let x = chunk(1, 2);
    let next = reloaded
        .stage(committed.get(), &x.to_vec_f32(), 1, STAGING)
        .unwrap();
    assert_eq!(next.signal, reference.apply(&x));
    check(&next.state, &reference);
}

#[test]
fn reject_wrong_feedback_weight_scope_or_payload_and_preserve_tensor_fallback() {
    let group = SharedWeightGroup::new("audio");
    let mut g = graph(1);
    let ports = pairs(&g);
    assert!(ConvChainPlan::probe(&g, &[ports[1], ports[0]]).is_none());
    assert!(ConvChainPlan::probe(&g, &ports[..1]).is_none());
    let cpu = CpuExecutionProvider::new().unwrap();
    let legacy = CpuExecutionProvider::for_ort_plugin().unwrap();
    let select = |g: &Graph, provider: &CpuExecutionProvider, limit| {
        ConvChain::select(
            ConvChainPlan::probe(g, &ports).unwrap(),
            &[provider],
            &WeightStore::new(),
            &group,
            limit,
        )
        .map_err(|e| e.to_string())
    };
    let declined = select(&g, &legacy, 0).unwrap();
    assert!(declined.program.is_none());
    assert_eq!(declined.declines.len(), 1);
    assert!(
        select(&g, &cpu, WEIGHT_BYTES - 1)
            .err()
            .unwrap()
            .contains("initializer bytes")
    );
    assert_eq!(group.active_session_count(), 0);
    let chain = compile(&g, &group);
    assert!(chain.initial(vec![vec![]]).is_err());
    assert!(chain.initial(vec![vec![], vec![]]).is_err());
    let state = chain
        .initial(empty().map(|t| t.to_vec_f32()).into())
        .unwrap();
    let input = vec![1.; CHANNELS];
    assert!(chain.stage(&state, &input, 2, STAGING).is_err());
    let other = compile(&g, &SharedWeightGroup::new("audio"));
    assert!(other.stage(&state, &input, 1, STAGING).is_err());
    let weight = *g.initializers().keys().next().unwrap();
    let replace = |g: &mut Graph, bytes| {
        g.set_initializer(
            weight,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![CHANNELS, 1, 3],
                bytes,
            ))),
        )
    };
    replace(&mut g, vec![0; WEIGHT_BYTES]);
    let changed = compile(&g, &group);
    assert!(changed.stage(&state, &input, 1, STAGING).is_err());
    replace(&mut g, vec![0; WEIGHT_BYTES - 1]);
    assert!(select(&g, &cpu, WEIGHT_BYTES).is_err());
    drop(changed);
    drop(chain);
    assert_eq!(group.active_session_count(), 0);
    assert_eq!(group.stats().ep_weight_artifacts, 0);
}
