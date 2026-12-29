//! A coordinate history follows the same selected version as the KV rows.
//! Its logical length changes independently of any storage page size.
use super::*;
use nxrt_ir::Attribute;
use nxrt_mobius::{
    builder::{BundleField, BundleSpec, Module},
    nn::{PositionBiasInputs, PositionCausalMask},
};
use nxrt_session::state::{BundleOwner, StateOwner};

pub(super) fn model() -> anyhow::Result<Graph> {
    model_with_concat_axis(1)
}

fn model_with_concat_axis(axis: i64) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 32,
        max_inline_bytes: 512,
    });
    let cache = g.kv_state_input("kv")?;
    let p = g.symbol("past")?;
    let u = g.symbol("rows")?;
    let positions = g.bundle_input(
        "coordinates",
        BundleSpec {
            schema: "example.positions.v1".into(),
            fields: vec![BundleField {
                name: "rows".into(),
                dtype: DataType::Int32,
                shape: vec![1.into(), p],
            }],
        },
    )?;
    let step = g.input("ids", DataType::Int32, vec![1.into(), u])?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 1.into(), u, 2.into()],
    )?;
    let k = g.input(
        "k",
        DataType::Float32,
        vec![1.into(), 1.into(), u, 2.into()],
    )?;
    let v = g.input(
        "v",
        DataType::Float32,
        vec![1.into(), 1.into(), u, 2.into()],
    )?;
    let mut op = g.ops();
    let old = positions.read(&mut op)?.remove(0);
    let all = op.onnx(
        "Concat",
        &[(&old).into(), (&step).into()],
        &[("axis", Attribute::Int(axis))],
    )?;
    let mask = PositionCausalMask::new(None)?
        .forward(
            &mut op,
            PositionBiasInputs {
                query_positions: step,
                key_positions: all.clone(),
            },
        )?
        .into_value();
    let next = cache.append(&mut op, &k, &v)?;
    let y = next.attention(&mut op, &q, Some(&mask))?;
    g.output("y", &y)?;
    g.kv_state_output("next", &next)?;
    g.bundle_append_output("extended", &positions, 1, &all)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

fn coords(x: &[i32]) -> anyhow::Result<Tensor> {
    Ok(Tensor::from_raw(
        DataType::Int32,
        vec![1, x.len()],
        &x.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
    )?)
}

fn position_writer(
    graph: Graph,
    owner: &KvOwner,
    bundle: &BundleOwner,
    paged: bool,
) -> anyhow::Result<nxrt_session::state::BoundInvocation> {
    let session = InvocationSession::new(
        graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[
            ("kv", StateOwner::Kv(owner.clone())),
            ("coordinates", StateOwner::Bundle(bundle.clone())),
        ],
    )?;
    assert_eq!(session.row_provider().is_some(), paged);
    Ok(session.bind_slots(&[
        binding("data", "kv", Some("next")),
        binding("pos", "coordinates", Some("extended")),
    ])?)
}

#[test]
fn interior_cuts_keep_kv_and_positions_at_one_decision() -> anyhow::Result<()> {
    let store = pool(24)?;
    let cap = 8.try_into()?;
    for (paged, owner) in [
        (true, KvOwner::with_store(cap, Arc::new(store.clone()))),
        (false, KvOwner::dense(cap)),
    ] {
        let bundle = BundleOwner::new();
        // The same coordinate tensor drives StateReplace and the score rule.
        // A reader using the positive axis must resume every accepted cut.
        let mut writer = position_writer(model_with_concat_axis(-1)?, &owner, &bundle, paged)?;
        let mut reader = position_writer(model()?, &owner, &bundle, paged)?;
        let zeros = |n| Tensor::zeros(DataType::Float32, vec![1, 1, n, 2]);
        let kv = writer.session().initial(
            "kv",
            [
                zeros(2)?,
                Tensor::from_f32(&[1, 1, 2, 2], &[1., 0., 3., 0.])?,
            ],
        )?;
        let pos = writer
            .session()
            .initial_fields("coordinates", vec![("rows", coords(&[3, 1])?)])?;
        let head = StateSlots::start(&[("pos", pos), ("data", kv)])?;
        let initial = head.pin()?;
        let q = zeros(3)?;
        let v = Tensor::from_f32(&[1, 1, 3, 2], &[10., 0., 30., 0., 200., 0.])?;
        let ids = coords(&[5, 9, 2])?;
        let feeds = [("k", &q), ("v", &v), ("q", &q), ("ids", &ids)];
        let short = coords(&[5, 9])?;
        let bad = [("k", &q), ("v", &v), ("q", &q), ("ids", &short)];
        let error = writer
            .stage_append_chunk(head.reserve(initial.version())?, &bad)
            .err()
            .unwrap();
        assert!(error.to_string().contains("synchronized"), "{error}");
        for n in 0..=3usize {
            let branch = initial.fork();
            let base = branch.version()?;
            let proposal = writer.stage_append_chunk(branch.reserve(&base)?, &feeds)?;
            // The last row is visible to the first query despite being a
            // later decision. Its contribution is provisional.
            let output = proposal.inspect()?["y"].as_tensor().unwrap().to_vec_f32();
            assert!((output[0] - 53.5).abs() < 1e-4);
            if n == 0 {
                assert_eq!(proposal.cancellation().cancel(), WriteOutcome::Aborted);
                assert!(proposal.publish(NonZeroUsize::MIN).is_err());
                assert_eq!(branch.version()?, base);
                continue;
            }
            let cut = proposal.publish(n.try_into()?)?;
            assert_eq!(cut.version().epoch(), base.epoch() + 1);
            let saved = cut.get().get("pos")?.export_fields()?;
            assert_eq!(
                saved[0].1.as_bytes(),
                coords(&[3, 1, 5, 9, 2][..2 + n])?.as_bytes()
            );
            assert_eq!(cut.get().get("data")?.history()?.length, 2 + n);
            // A new query can see all accepted rows. Rejected rows must
            // affect neither its denominator nor its weighted sum.
            let q = zeros(1)?;
            let ids = coords(&[10])?;
            let out = reader.run(
                branch.reserve(cut.version())?,
                &[("k", &q), ("q", &q), ("v", &q), ("ids", &ids)],
            )?;
            let expected = [14., 44., 244.][n - 1] / (3 + n) as f32;
            let y = out.outputs["y"].as_tensor().unwrap().to_vec_f32();
            assert!((y[0] - expected).abs() < 1e-4, "{y:?} vs {expected}");
        }
        assert_eq!(head.version()?, *initial.version());
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn one_cut_keeps_equal_length_forks_distinct_across_sessions() -> anyhow::Result<()> {
    let cap = 8.try_into()?;
    let counts = StoreCounts::chunks();
    for (paged, owner) in [
        (true, KvOwner::with_store(cap, counts.observe(pool(12)?))),
        (false, KvOwner::dense(cap)),
    ] {
        let bundle = BundleOwner::new();
        let open = || position_writer(model()?, &owner, &bundle, paged);
        let mut prefill = open()?;
        let empty = prefill.session().empty_with(
            "kv",
            nxrt_ir::state::KvHistory {
                batch: 1,
                heads: 1,
                length: 0,
                key_width: 2,
                value_width: 2,
            },
        )?;
        let start = |x: &[i32]| -> anyhow::Result<_> {
            let prior = prefill
                .session()
                .initial_fields("coordinates", vec![("rows", coords(x)?)])?;
            Ok(StateSlots::start(&[
                ("pos", prior),
                ("data", empty.clone()),
            ])?)
        };
        let head = start(&[])?;
        let wrong = start(&[1])?;
        let zeros = Tensor::zeros(DataType::Float32, vec![1, 1, 2, 2])?;
        let values = Tensor::from_f32(&[1, 1, 2, 2], &[1., 0., 3., 0.])?;
        let ids = coords(&[3, 1])?;
        let feeds = [("k", &zeros), ("q", &zeros), ("v", &values), ("ids", &ids)];
        let bad = wrong.version()?;
        assert!(prefill.run(wrong.reserve(&bad)?, &feeds).is_err());
        assert_eq!(wrong.version()?, bad);
        let base = prefill.run(head.reserve(&head.version()?)?, &feeds)?;
        assert_eq!(
            base.outputs["y"].as_tensor().unwrap().to_vec_f32(),
            [2., 0., 3., 0.]
        );
        assert_eq!(base.outputs.len(), 1);
        assert_eq!(prefill.session().has_tensor_projection(), !paged);
        drop(prefill);
        let branch = base.state.fork();
        let mut decode = open()?;
        let q = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 2])?;
        let v = Tensor::from_f32(&[1, 1, 1, 2], &[5., 0.])?;
        let high = coords(&[8])?;
        let low = coords(&[0])?;
        let a = [("k", &q), ("q", &q), ("v", &v), ("ids", &high)];
        let b = [("k", &q), ("q", &q), ("v", &v), ("ids", &low)];
        let pending = decode.stage(head.reserve(base.state.version())?, &a)?;
        assert_eq!(
            pending.inspect()?["y"].as_tensor().unwrap().to_vec_f32(),
            [3., 0.]
        );
        drop(pending);
        assert_eq!(head.version()?, *base.state.version());
        // Both histories must recover the same invocation, including when
        // the page store can rewind by prefix and the tuple needs a pin.
        let first = NonZeroUsize::MIN;
        let chain = decode
            .stage(head.reserve(base.state.version())?, &b)?
            .retain(2.try_into()?)
            .advance(&mut decode, &a)?;
        assert_eq!(
            chain.recovery(first, "pos")?,
            nxrt_session::state::SlotRecovery::Retained
        );
        let left = chain.publish(first)?;
        let right = decode.run(branch.reserve(&branch.version()?)?, &a)?;
        assert_eq!(
            left.outputs["y"].as_tensor().unwrap().to_vec_f32(),
            [5., 0.]
        );
        for (state, want) in [
            (&left.state, &[3, 1, 0][..]),
            (&right.state, &[3, 1, 8][..]),
            (&base.state, &[3, 1][..]),
        ] {
            assert_eq!(state.get().get("data")?.history()?.length, want.len());
            let fields = state.get().get("pos")?.export_fields()?;
            assert_eq!(fields[0].1.as_bytes(), coords(want)?.as_bytes());
        }
        // A coordinate between the two tails reads different keys.
        let middle = coords(&[2])?;
        let follow = [("k", &q), ("q", &q), ("v", &v), ("ids", &middle)];
        let x = decode.run(head.reserve(left.state.version())?, &follow)?;
        let y = decode.run(branch.reserve(right.state.version())?, &follow)?;
        assert!((x.outputs["y"].as_tensor().unwrap().to_vec_f32()[0] - 13. / 3.).abs() < 1e-5);
        assert_eq!(y.outputs["y"].as_tensor().unwrap().to_vec_f32(), [4., 0.]);
        head.reserve(x.state.version())?.restore(&base.state)?;
        let retry = decode.run(head.reserve(&head.version()?)?, &a)?;
        assert_eq!(
            retry.outputs["y"].as_tensor().unwrap().to_vec_f32(),
            right.outputs["y"].as_tensor().unwrap().to_vec_f32()
        );
        assert_eq!(decode.session().has_tensor_projection(), !paged);
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn append_proof_rejects_unrelated_replacements() -> anyhow::Result<()> {
    let g = model()?;
    let replace = g
        .nodes()
        .iter()
        .find(|(_, n)| n.op_type == "StateReplace")
        .unwrap()
        .0;
    for axis in [None, Some(-1), Some(0), Some(2)] {
        let mut bad = g.clone();
        let mut node = bad.node_mut(replace);
        node.attributes_mut().remove("append_axis");
        if let Some(axis) = axis {
            node.attributes_mut()
                .insert("append_axis".into(), Attribute::Int(axis));
        }
        assert!(nxrt_ir::state::native_schema(&bad).is_err());
    }
    for name in ["Concat", "StateReplace"] {
        let mut bad = g.clone();
        let id = bad
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == name)
            .unwrap()
            .0;
        let step = bad
            .inputs()
            .iter()
            .copied()
            .find(|&id| bad.value(id).name.as_deref() == Some("ids"))
            .unwrap();
        bad.replace_input(id, usize::from(name == "StateReplace"), Some(step));
        let err = nxrt_ir::state::native_schema(&bad).unwrap_err();
        assert!(err.contains("append_axis"), "{err}");
    }
    Ok(())
}

pub(super) fn features_graph(dynamic: bool, append: bool) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 8,
        max_inline_bytes: 64,
    });
    let p = g.symbol("previous")?;
    let n = g.symbol("count")?;
    let width = if dynamic {
        g.symbol("width")?
    } else {
        2.into()
    };
    let state = g.bundle_input(
        "prior",
        BundleSpec {
            schema: "example.features.v1".into(),
            fields: vec![BundleField {
                name: "frames".into(),
                dtype: DataType::Float32,
                shape: vec![p, width],
            }],
        },
    )?;
    let step = g.input("features", DataType::Float32, vec![n, width])?;
    let mut op = g.ops();
    let old = state.read(&mut op)?.remove(0);
    let all = op.onnx(
        "Concat",
        &[(&old).into(), (&step).into()],
        &[("axis", Attribute::Int(0))],
    )?;
    if append {
        if !dynamic {
            assert!(g.bundle_append_output("bad", &state, 1, &all).is_err());
        }
        g.bundle_append_output("next", &state, 0, &all)?;
    } else {
        let unchanged = state.replace(&mut op, &[("frames", &old)])?;
        g.bundle_output("next", &unchanged)?;
    }
    g.output("also_visible", &all)?;
    Ok(g.finish()?)
}

fn features_session(
    owner: &BundleOwner,
    dynamic: bool,
    append: bool,
) -> anyhow::Result<InvocationSession> {
    Ok(InvocationSession::new(
        features_graph(dynamic, append)?,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[("prior", owner.clone())],
    )?)
}

#[test]
fn empty_needs_an_append_and_fixed_remaining_axes_in_every_consumer() -> anyhow::Result<()> {
    let owner = BundleOwner::new();
    let input = |dynamic, append| -> anyhow::Result<_> {
        Ok(features_session(&owner, dynamic, append)?.shared_state_input("prior")?)
    };
    let growing = input(false, true)?;
    let fixed = input(false, false)?;
    let variable_width = input(true, true)?;
    let empty = growing.clone().intersect(input(false, true)?)?.empty()?;
    assert_eq!(empty.export_fields()?[0].1.shape, [0, 2]);
    for needs_seed in [
        growing.clone().intersect(fixed.clone())?,
        fixed.intersect(growing)?,
        variable_width,
    ] {
        assert!(!needs_seed.supports_empty_bundle());
        assert!(
            needs_seed
                .zeroed_fields(&nxrt_session::HostTensorAllocator::standalone())
                .is_err()
        );
        assert!(
            needs_seed
                .empty()
                .err()
                .unwrap()
                .to_string()
                .contains("initial_fields")
        );
        needs_seed.initial_fields(vec![(
            "frames",
            Tensor::zeros(DataType::Float32, vec![0, 2])?,
        )])?;
    }
    Ok(())
}

// No KV, reader recognition or model metadata is required for this transition.
#[test]
fn time_major_features_append_across_varying_steps() -> anyhow::Result<()> {
    let mut session = features_session(&BundleOwner::new(), false, true)?;
    let mut prior = session.empty("prior")?;
    let mut want = Vec::new();
    for features in [&[1., 2., 3., 4.][..], &[5., 6.], &[7., 8., 9., 10.]] {
        let step = Tensor::from_f32(&[features.len() / 2, 2], features)?;
        let out = session.invoke(&[("features", &step)], &[("prior", &prior)])?;
        want.extend_from_slice(features);
        assert_eq!(out.tensor("also_visible")?.to_vec_f32(), want);
        prior = out.state("next")?.clone();
        assert_eq!(prior.export_fields()?[0].1.to_vec_f32(), want);
    }
    Ok(())
}
