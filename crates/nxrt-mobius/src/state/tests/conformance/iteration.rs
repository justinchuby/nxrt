//! One stochastic iteration spans three independently placed sessions.
//! Only the joint solver and RNG cut can be resumed.
use super::*;
use nxrt_session::state::{
    BoundInvocation, BundleOwner, SlotBinding, StateHandle, StateInputs, StateSlots, TensorLink,
    WriteOutcome,
};

type Check<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn encode() -> Check<Tensor> {
    let mut g = builder();
    let prompt = g.input("prompt", DataType::Float32, vec![4.into()])?;
    let cond = g.ops().add(&prompt, &prompt)?;
    g.output("conditioning", &cond)?;
    let mut encoder = session(g.finish()?);
    let input = float(&[4], &[0.5, -1., 1.5, 0.]);
    Ok(encoder.run(&[("prompt", &input)])?.remove(0))
}

fn sampler(owner: &BundleOwner) -> Check<BoundInvocation> {
    let mut g = builder();
    let stream = g.rng_input("checkpoint")?;
    let (noise, updated) = g.ops().rng_draw(&stream, &[4], RngDistribution::Uniform)?;
    g.output("sample", &noise)?;
    g.rng_output("next", &updated)?;
    Ok(
        open_checkpoint(&g.finish()?, owner)?.bind_slots(&[SlotBinding {
            slot: "rng",
            input: "checkpoint",
            successor: Some("next"),
        }])?,
    )
}

fn solver(owner: &BundleOwner, update: bool, metal: bool) -> Check<BoundInvocation> {
    let mut g = builder();
    let checkpoint = g.bundle_input(
        "checkpoint",
        BundleSpec {
            schema: "example.iteration.v1".into(),
            fields: ["latent", "prior"]
                .map(|name| BundleField {
                    name: name.into(),
                    dtype: DataType::Float32,
                    shape: vec![4.into()],
                })
                .into(),
        },
    )?;
    let fields = checkpoint.read(&mut g.ops())?;
    let (x, prior) = (&fields[0], &fields[1]);
    if update {
        let noise = g.input("noise", DataType::Float32, vec![4.into()])?;
        let cond = g.input("conditioning", DataType::Float32, vec![4.into()])?;
        let scale = g.input("scale", DataType::Float32, vec![4.into()])?;
        let mut op = g.ops();
        let target = op.add(&noise, &cond)?;
        let dx = op.sub(&target, x)?;
        let delta = op.sub(&dx, prior)?;
        let scaled = op.mul(&delta, &scale)?;
        let next = op.add(x, &scaled)?;
        let updated = checkpoint.replace(&mut op, &[("latent", &next), ("prior", &dx)])?;
        g.bundle_output("updated", &updated)?;
    } else {
        let image = g.ops().add(x, prior)?;
        g.output("image", &image)?;
    }
    Ok(
        checkpoint_on(&g.finish()?, owner, metal)?.bind_slots(&[SlotBinding {
            slot: "solver",
            input: "checkpoint",
            successor: update.then_some("updated"),
        }])?,
    )
}

#[test]
fn chain_commits_solver_and_draws_together() -> Check {
    iteration(false)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement for the solver"]
fn metal_chain_commits_solver_and_draws_together() -> Check {
    iteration(true)
}

fn iteration(metal: bool) -> Check {
    let rng_owner = BundleOwner::new();
    let mut random = sampler(&rng_owner)?;
    let owner = BundleOwner::new();
    let mut denoise = solver(&owner, true, metal)?;
    let mut decode = solver(&owner, false, false)?;
    assert!(decode.is_read_only());
    let stream = random.session().initial_fields(
        "checkpoint",
        vec![(RngState::FIELD, Tensor::zeros(DataType::Uint32, vec![6])?)],
    )?;
    let initial = denoise.session().initial_fields(
        "checkpoint",
        vec![
            ("latent", float(&[4], &[0.; 4])),
            ("prior", float(&[4], &[0.; 4])),
        ],
    )?;
    let head = StateSlots::start(&[("rng", stream), ("solver", initial)])?;
    let cold = head.pin()?;
    let conditioning = [1., -2., 3., 0.];
    let cond = encode()?;
    assert_eq!(cond.to_vec_f32(), conditioning);
    let scale = float(&[4], &[0.5; 4]);
    let inputs = [("conditioning", &cond), ("scale", &scale)];
    let link = [TensorLink {
        output: "sample",
        input: "noise",
    }];
    let sample = |p: &nxrt_session::state::PendingInvocation| -> Check<Vec<f32>> {
        Ok(p.inspect()?["sample"].as_tensor().unwrap().to_vec_f32())
    };

    for (output, input, expected) in [
        ("missing", "noise", "missing"),
        ("sample", "conditioning", "duplicate input"),
    ] {
        let ticket = head.reserve(cold.version())?;
        let receipt = ticket.receipt();
        let error = random
            .stage(ticket, &[])?
            .then(&mut denoise, &[TensorLink { output, input }], &inputs)
            .err()
            .expect("invalid link");
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(receipt.outcome(), Some(&WriteOutcome::Aborted));
        assert_eq!(&head.version()?, cold.version());
    }

    let ticket = head.reserve(cold.version())?;
    let cancel = ticket.cancellation();
    let pending = random.stage(ticket, &[])?;
    let first_draw = sample(&pending)?;
    let pending = pending.then(&mut denoise, &link, &inputs)?;
    assert!(pending.inspect()?.is_empty());
    // Abort after both writers have finished but before the readout.
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(pending.then(&mut decode, &[], &[]).is_err());
    assert_eq!(&head.version()?, cold.version());

    // An uninterrupted sampler provides an independent oracle for the
    // draws, including after cancellation, session replacement and fork.
    let sequence = cold.fork();
    let mut uninterrupted = sampler(&rng_owner)?;
    drop(cold);
    struct Branch {
        head: StateHandle<StateSlots>,
        gain: f32,
        x: [f32; 4],
        prior: [f32; 4],
    }
    let mut branches = vec![Branch {
        head,
        gain: 0.5,
        x: [0.; 4],
        prior: [0.; 4],
    }];
    for step in 1..=17 {
        let reference = uninterrupted.run(sequence.reserve(&sequence.version()?)?, &[])?;
        let expected_noise = reference.outputs["sample"]
            .as_tensor()
            .unwrap()
            .to_vec_f32();
        if step == 16 {
            // Drop the parent and reload all three sessions. Only the joint
            // snapshot and the encoder output should survive the handoff.
            let parent = branches.pop().unwrap();
            let cut = parent.head.pin()?;
            branches = [0.125, 0.25, 0.5, 1.]
                .into_iter()
                .map(|gain| Branch {
                    head: cut.fork(),
                    gain,
                    x: parent.x,
                    prior: parent.prior,
                })
                .collect();
            for branch in &branches {
                assert!(std::ptr::eq(branch.head.pin()?.get(), cut.get()));
            }
            random = sampler(&rng_owner)?;
            denoise = solver(&owner, true, metal)?;
            decode = solver(&owner, false, false)?;
        }
        branches.reverse();
        for branch in &mut branches {
            let head = &branch.head;
            let base = head.pin()?;
            let pending = random.stage(head.reserve(base.version())?, &[])?;
            let noise = sample(&pending)?;
            if step == 1 {
                assert_eq!(noise, first_draw);
            }
            assert_eq!(noise, expected_noise);
            let (x, prior) = (&mut branch.x, &mut branch.prior);
            for i in 0..4 {
                let dx = noise[i] + conditioning[i] - x[i];
                x[i] += (dx - prior[i]) * branch.gain;
                prior[i] = dx;
            }
            let scale = float(&[4], &[branch.gain; 4]);
            let scoped = [
                ("conditioning", cond.borrow_host()?),
                ("scale", scale.borrow_host()?),
            ];
            let pending = pending.then(&mut denoise, &link, StateInputs::ScopedHost(&scoped))?;
            assert_eq!(&head.version()?, base.version());
            let done = pending.then(&mut decode, &[], &[])?.publish()?;
            assert_eq!(
                done.state.version().epoch(),
                if step <= 15 { step } else { step - 15 }
            );
            assert_eq!(done.outputs.len(), 1);
            let image = done.outputs["image"].as_tensor().unwrap().to_vec_f32();
            let fields = done.state.get().get("solver")?.export_fields()?;
            let words = done.state.get().get("rng")?.export_fields()?;
            assert_eq!(
                words[0].1.as_bytes(),
                [step as u32, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
            );
            assert_eq!(fields[0].1.to_vec_f32(), *x);
            assert_eq!(fields[1].1.to_vec_f32(), *prior);
            assert_eq!(image, std::array::from_fn::<_, 4, _>(|i| x[i] + prior[i]));
        }
        if step == 2 {
            denoise = solver(&owner, true, false)?;
        }
    }
    assert!(branches.windows(2).all(|pair| pair[0].x != pair[1].x));
    assert_eq!(cond.to_vec_f32(), conditioning);
    Ok(())
}
