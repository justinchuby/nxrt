//! Synchronous tensor bridge over the example's public ABI. Check all rows
//! against an independent scalar reference after each session change.
use super::*;
use nxrt_session::state::StateSession;

struct Prefix {
    key: Tensor,
    value: Tensor,
    expected_key: Vec<f32>,
    expected_value: Vec<f32>,
}

fn rows(n: usize, width: usize, offset: usize) -> Vec<f32> {
    (0..n * width)
        .map(|i| (((i + offset) * 7 % 29) as f32 - 14.) / 16.)
        .collect()
}

fn tensor(width: usize, values: &[f32]) -> Result<Tensor, Box<dyn Error>> {
    Ok(Tensor::from_f32(
        &[1, 1, values.len() / width, width],
        values,
    )?)
}

impl Prefix {
    fn append(
        &self,
        session: &mut StateSession,
        n: usize,
        offset: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let q = rows(n, 2, offset);
        let k = rows(n, 2, offset + 3);
        let v = rows(n, 3, offset + 8);
        let outputs = session.run(&[
            ("past_key_values.0.key", &self.key),
            ("past_key_values.0.value", &self.value),
            ("query", &tensor(2, &q)?),
            ("key", &tensor(2, &k)?),
            ("value", &tensor(3, &v)?),
        ])?;
        let [context, key, value]: [Tensor; 3] = outputs
            .try_into()
            .map_err(|_| "expected context and a KV pair")?;
        self.check();
        let expected_key = [self.expected_key.as_slice(), &k].concat();
        let expected_value = [self.expected_value.as_slice(), &v].concat();
        assert_eq!(context.shape, [1, 1, n, 3]);
        let output = context.to_vec_f32();
        for (query, actual) in q.chunks_exact(2).zip(output.chunks_exact(3)) {
            let scores = expected_key
                .chunks_exact(2)
                .map(|row| {
                    ((f64::from(row[0]) * f64::from(query[0])
                        + f64::from(row[1]) * f64::from(query[1]))
                        / 2f64.sqrt())
                    .exp()
                })
                .collect::<Vec<_>>();
            let sum = scores.iter().sum::<f64>();
            for (i, &x) in actual.iter().enumerate() {
                let want = scores
                    .iter()
                    .zip(expected_value.chunks_exact(3))
                    .map(|(s, row)| s * f64::from(row[i]))
                    .sum::<f64>()
                    / sum;
                assert!((f64::from(x) - want).abs() < 2e-5, "context {x} vs {want}");
            }
        }
        let result = Self {
            key,
            value,
            expected_key,
            expected_value,
        };
        result.check();
        Ok(result)
    }
    fn check(&self) {
        for (actual, expected, d) in [
            (&self.key, &self.expected_key, 2),
            (&self.value, &self.expected_value, 3),
        ] {
            assert_eq!(actual.shape, [1, 1, expected.len() / d, d]);
            assert_eq!(actual.to_vec_f32(), *expected);
        }
    }
}

pub(super) fn run(file: &std::path::Path, mut middle: StateSession) -> Result<(), Box<dyn Error>> {
    let cpu = || -> Result<StateSession, Box<dyn Error>> {
        let (graph, weights) = nxrt_loader::load_model_ir_with_weights(file, &Default::default())?;
        let binding = super::feedback(&graph)?;
        Ok(InferenceSession::builder()
            .device(DevicePreference::Cpu)
            .build_kv_graph(graph, weights, &[binding])?)
    };
    let root = Prefix {
        key: tensor(2, &[])?,
        value: tensor(3, &[])?,
        expected_key: vec![],
        expected_value: vec![],
    };
    let parent = root.append(&mut cpu()?, 15, 0)?;
    // The CPU producer has been destroyed. Drop a completed candidate,
    // then retry the same shape with different rows from the old version.
    drop(parent.append(&mut middle, 2, 16)?);
    let next = parent.append(&mut middle, 2, 23)?;
    let child = next.append(&mut middle, 1, 7)?;
    let error = child
        .append(&mut middle, 47, 32)
        .err()
        .ok_or("capacity guard skipped")?;
    if !error.to_string().contains("capacity") {
        return Err(error);
    }
    drop(middle);
    child.check();
    next.check();
    parent.check();
    let mut consumer = cpu()?;
    child.append(&mut consumer, 1, 44)?;
    parent.append(&mut consumer, 1, 47)?;
    println!("handoff passed: 15 -> cancel 17 -> 17 -> 18 -> reject 65 -> 19, fork 15 -> 16");
    Ok(())
}
