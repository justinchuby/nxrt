//! Second-order UniPC (BH2) for shifted flow predictions. Compute scalar
//! coefficients once per request and keep only the previous clean estimate and difference.
use super::*;

const WIDTH: usize = 5;

#[derive(Clone, Copy)]
pub struct Flow {
    pub training_steps: usize,
    pub shift: f32,
}

impl Flow {
    /// Keep integer model times distinct, including the first point just
    /// below unit noise. The smallest slope of the shift is min(s,1/s).
    pub fn max_steps(self) -> Result<usize> {
        if !(2..=65536).contains(&self.training_steps)
            || !(self.shift > 0. && self.shift.is_finite())
        {
            return Err(invalid(
                "UniPC requires 2..=65536 training steps and a positive finite flow shift",
            ));
        }
        let max = (self.training_steps - 1) as f32 * self.shift.min(self.shift.recip());
        if max < 1. {
            return Err(invalid(
                "UniPC flow shift collapses the training grid; reduce the shift range",
            ));
        }
        Ok((max as usize).min(10000))
    }

    pub fn grid(self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let requested = g.input("steps", DataType::Int64, vec![])?;
        let op = &mut g.ops();
        let count = bounded_extent(op, &requested, 1, self.max_steps()?)?;
        let i = op.onnx(
            "Range",
            &[Input::I64(0), (&count).into(), Input::I64(1)],
            &[],
        )?;
        let first = op.onnx("Equal", &[(&i).into(), Input::I64(0)], &[])?;
        let prev = op.onnx("Sub", &[(&i).into(), Input::I64(1)], &[])?;
        let last = op.onnx("Sub", &[(&count).into(), Input::I64(1)], &[])?;
        let active = op.onnx("Less", &[(&i).into(), (&last).into()], &[])?;
        let next = op.onnx("Add", &[(&i).into(), Input::I64(1)], &[])?;
        let next = op.onnx("Min", &[(&next).into(), (&last).into()], &[])?;

        // Shift the descending linspace from 1 towards 1/T, excluding 1/T.
        let train = self.training_steps as i64;
        let total = op.onnx("Mul", &[(&count).into(), Input::I64(train)], &[])?;
        let offset = op.onnx("Mul", &[(&i).into(), Input::I64(train - 1)], &[])?;
        let base = op.sub(&total, &offset)?;
        let base = op.cast(&base, F)?;
        let offset = op.cast(&offset, F)?;
        let weighted = op.onnx("Mul", &[(&base).into(), Input::F32(self.shift)], &[])?;
        let denom = op.add(&offset, &weighted)?;
        let sigma = op.div(&weighted, &denom)?;
        let sigma = op.onnx(
            "Where",
            &[(&first).into(), Input::F32(1. - 1e-6), (&sigma).into()],
            &[],
        )?;
        let time = op.onnx("Mul", &[(&sigma).into(), Input::F32(train as f32)], &[])?;
        let time = op.unary("Floor", &time)?;
        let alpha = op.onnx("Sub", &[Input::F32(1.), (&sigma).into()], &[])?;
        let odds = op.div(&alpha, &sigma)?;
        let lambda = op.unary("Log", &odds)?;
        let later = gather(op, &lambda, &next)?;
        let delta = op.sub(&later, &lambda)?;
        // A dummy interval keeps all arithmetic finite at the terminal
        // clean sample. Both second-order weights are masked out there.
        let h = op.onnx(
            "Where",
            &[(&active).into(), (&delta).into(), Input::F32(1.)],
            &[],
        )?;
        let before = gather(op, &h, &prev)?;
        let q = op.div(&delta, &before)?;
        let q = op.onnx(
            "Where",
            &[(&first).into(), Input::F32(0.), (&q).into()],
            &[],
        )?;
        let half = op.onnx("Mul", &[(&q).into(), Input::F32(0.5)], &[])?;
        let following = gather(op, &sigma, &next)?;
        let ratio = op.div(&following, &sigma)?;
        let ratio = op.onnx(
            "Where",
            &[(&active).into(), (&ratio).into(), Input::F32(0.)],
            &[],
        )?;
        let gain = op.onnx("Sub", &[Input::F32(1.), (&ratio).into()], &[])?;
        let extrapolate = op.mul(&gain, &half)?;

        // Solve the 2x2 BH2 corrector analytically. Relative node r=-1/q.
        // b1 = 1/(1-exp(-h)) - 1/h, b2 = b1 + (1-2*b1)/h.
        let neg = op.unary("Neg", &h)?;
        let exp = op.unary("Exp", &neg)?;
        let span = op.onnx("Sub", &[Input::F32(1.), (&exp).into()], &[])?;
        let inv = op.unary("Reciprocal", &span)?;
        let inv_h = op.unary("Reciprocal", &h)?;
        let b1 = op.sub(&inv, &inv_h)?;
        let twice = op.add(&b1, &b1)?;
        let diff = op.onnx("Sub", &[(&twice).into(), Input::F32(1.)], &[])?;
        let d = op.mul(&diff, &inv_h)?;
        let numerator = op.mul(&d, &q)?;
        let denominator = op.onnx("Add", &[(&q).into(), Input::F32(1.)], &[])?;
        let old = op.div(&numerator, &denominator)?;
        let new = op.sub(&b1, &old)?;
        let new = op.onnx(
            "Where",
            &[(&first).into(), Input::F32(0.5), (&new).into()],
            &[],
        )?;
        // The next invocation already receives the predictor. Apply only
        // the difference between corrected and predicted history weights.
        let old = op.mul(&old, &q)?;
        let old = op.sub(&old, &half)?;
        let mut lag = |weight: &Value| -> Result<Value> {
            let scaled = op.mul(&gain, weight)?;
            let prior = gather(op, &scaled, &prev)?;
            // Gather(-1) wraps to the final row at startup.
            op.onnx(
                "Where",
                &[(&first).into(), Input::F32(0.), (&prior).into()],
                &[],
            )
        };
        let old = lag(&old)?;
        let new = lag(&new)?;
        // Fold UniC into the next predictor in the small coefficient table.
        // The terminal ratio and extrapolation are both zero.
        let old = op.mul(&ratio, &old)?;
        let new = op.mul(&ratio, &new)?;
        let new = op.add(&new, &extrapolate)?;
        let (rows, n) = schedule::rows_and_count(op, [time, sigma, ratio, old, new])?;
        g.output("rows", &rows)?;
        g.output("evaluations", &n)?;
        g.finish()
    }
}

fn gather(op: &mut OpBuilder<'_>, x: &Value, i: &Value) -> Result<Value> {
    op.onnx("Gather", &[x.into(), i.into()], &[])
}

pub fn prepare(shape: LatentShape, limits: Limits, guided: bool) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let dims = shape.dims(&mut g, guided)?;
    let state = g.input("state", F, dims)?;
    let row = schedule_row(&mut g, WIDTH)?;
    let time = column(&mut g.ops(), &row, 0)?;
    prepare_batch(&mut g, &state, state.clone(), time, guided, false)?;
    g.output("row", &row)?;
    g.finish()
}

pub fn update(shape: LatentShape, limits: Limits) -> Result<Graph> {
    let mut g = GraphBuilder::new(limits);
    let dims = shape.dims(&mut g, false)?;
    let row = g.input("row", F, vec![WIDTH.into()])?;
    let mut input = |name| g.input(name, F, dims.clone());
    let state = input("state")?;
    let prediction = input("estimate")?;
    let previous = input("previous")?;
    let delta = input("delta")?;
    let op = &mut g.ops();
    let sigma = column(op, &row, 1)?;
    let ratio = column(op, &row, 2)?;
    let old = column(op, &row, 3)?;
    let new = column(op, &row, 4)?;
    // Convert the velocity before correcting the state, as in UniC.
    let residual = op.mul(&prediction, &sigma)?;
    let current = op.sub(&state, &residual)?;
    let d1 = op.sub(&current, &previous)?;
    let a = op.mul(&old, &delta)?;
    let b = op.mul(&new, &d1)?;
    let correction = op.add(&a, &b)?;
    let retained = op.mul(&residual, &ratio)?;
    let base = op.add(&current, &retained)?;
    let next = op.add(&base, &correction)?;
    g.output("next_state", &next)?;
    g.output("current", &current)?;
    g.output("difference", &d1)?;
    g.finish()
}

#[test]
fn unipc_flow_matches_diffusers_across_step_counts_and_shifts() {
    use super::tests::session;
    use nxrt_session::Tensor;
    let limits = Limits {
        max_nodes: 160,
        max_inline_bytes: 2048,
    };
    let shape = LatentShape::Volume {
        batch: 1,
        channels: 1,
        frames: 1,
        height: 1,
        width: 1,
    };
    let mut coordinate = session(prepare(shape, limits, false).unwrap());
    let mut solver = session(update(shape, limits).unwrap());
    let sample = |x| Tensor::from_f32(&[1, 1, 1, 1, 1], &[x]).unwrap();
    // Diffusers 0.44.0, predict_x0, flow_prediction, BH2. Evaluate
    // 0.31*x + 0.00012*t on the uncorrected state at each integer time.
    for (shift, targets) in [
        (
            3.,
            [
                0.038820207,
                0.07234259,
                0.09958709,
                0.11220428,
                0.11926427,
                0.11983228,
            ],
        ),
        (
            1.,
            [
                0.038820207,
                0.08360656,
                0.112640075,
                0.119453415,
                0.11994331,
                0.119824745,
            ],
        ),
        (
            5.,
            [
                0.038820207,
                0.06364606,
                0.089026816,
                0.104375504,
                0.117484,
                0.11981484,
            ],
        ),
    ] {
        let cfg = Flow {
            training_steps: 1000,
            shift,
        };
        let mut grid = session(cfg.grid(limits).unwrap());
        for n in [0, i64::MAX, cfg.max_steps().unwrap() as i64 + 1] {
            let count = Tensor::from_i64(&[], &[n]).unwrap();
            assert!(grid.run(&[("steps", &count)]).is_err());
        }
        for (n, expected) in [1, 2, 4, 7, 20, 100].into_iter().zip(targets) {
            let steps = Tensor::from_i64(&[], &[n]).unwrap();
            let rows = grid.run(&[("steps", &steps)]).unwrap();
            assert_eq!(rows[1].to_vec_i64(), [n]);
            assert!(rows[0].to_vec_f32().iter().all(|v| v.is_finite()));
            let mut state = sample(0.23);
            let mut previous = sample(0.23);
            let mut delta = sample(0.23);
            for i in 0..n {
                let step = Tensor::from_i64(&[], &[i]).unwrap();
                let point = coordinate
                    .run(&[("step", &step), ("schedule", &rows[0]), ("state", &state)])
                    .unwrap();
                let time = point[1].to_vec_f32()[0];
                let velocity = sample(point[0].to_vec_f32()[0] * 0.31 + time * 0.00012);
                let [next, current, difference]: [_; 3] = solver
                    .run(&[
                        ("row", &point[2]),
                        ("state", &state),
                        ("previous", &previous),
                        ("delta", &delta),
                        ("estimate", &velocity),
                    ])
                    .unwrap()
                    .try_into()
                    .ok()
                    .unwrap();
                delta = difference;
                previous = current;
                state = next;
                if n == 4 && shift == 3. {
                    let j = i as usize;
                    assert_eq!(time, [999., 900., 750., 500.][j]);
                    let target = [0.21090512, 0.18573532, 0.15348469, 0.09958709][j];
                    assert!(
                        (state.to_vec_f32()[0] - target).abs() < 2e-6,
                        "{j} {:?} vs {target}",
                        state.to_vec_f32()
                    );
                }
            }
            let actual = state.to_vec_f32()[0];
            assert!(
                (actual - expected).abs() < 3e-6,
                "shift {shift}, {n} steps: {actual} vs {expected}"
            );
        }
    }
}
