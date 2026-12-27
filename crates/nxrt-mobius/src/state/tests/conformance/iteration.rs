//! One stochastic iteration spans three independently placed sessions.
//! Only the joint solver and RNG cut can be resumed.
use super::*;
use nxrt_session::state::{
    BoundInvocation, BundleOwner, SlotBinding, StateInputs, StateSlots, TensorLink, WriteOutcome,
};

type Check<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn sampler() -> Check<BoundInvocation> {
    let mut g = builder();
    let stream = g.rng_input("checkpoint")?;
    let (noise, updated) = g.ops().rng_draw(&stream, &[4], RngDistribution::Uniform)?;
    g.output("sample", &noise)?;
    g.rng_output("next", &updated)?;
    Ok(
        open_checkpoint(&g.finish()?, &BundleOwner::new())?.bind_slots(&[SlotBinding {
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
        let mut op = g.ops();
        let target = op.add(&noise, &cond)?;
        let dx = op.sub(&target, x)?;
        let delta = op.sub(&dx, prior)?;
        let scale = constant(&mut op, &[4], &[0.5; 4]);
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
    let mut random = sampler()?;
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
    let cond = float(&[4], &conditioning);
    let inputs = [("conditioning", &cond)];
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

    let mut x = [0f32; 4];
    let mut prior = [0f32; 4];
    for step in 1..=4 {
        let base = head.pin()?;
        let pending = random.stage(head.reserve(base.version())?, &[])?;
        let noise = sample(&pending)?;
        if step == 1 {
            assert_eq!(noise, first_draw);
        }
        for i in 0..4 {
            let dx = noise[i] + conditioning[i] - x[i];
            x[i] += (dx - prior[i]) * 0.5;
            prior[i] = dx;
        }
        let scoped = [("conditioning", cond.borrow_host()?)];
        let pending = pending.then(&mut denoise, &link, StateInputs::ScopedHost(&scoped))?;
        assert_eq!(&head.version()?, base.version());
        let done = pending.then(&mut decode, &[], &[])?.publish()?;
        assert_eq!(done.state.version().epoch(), step);
        assert_eq!(done.outputs.len(), 1);
        let image = done.outputs["image"].as_tensor().unwrap().to_vec_f32();
        let fields = done.state.get().get("solver")?.export_fields()?;
        let words = done.state.get().get("rng")?.export_fields()?;
        assert_eq!(
            words[0].1.as_bytes(),
            [step as u32, 0, 0, 0, 0, 0].map(u32::to_le_bytes).concat()
        );
        assert_eq!(fields[0].1.to_vec_f32(), x);
        assert_eq!(fields[1].1.to_vec_f32(), prior);
        assert_eq!(image, std::array::from_fn::<_, 4, _>(|i| x[i] + prior[i]));
        if step == 2 {
            denoise = solver(&owner, true, false)?;
        }
    }
    Ok(())
}
