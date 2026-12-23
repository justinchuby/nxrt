//! Immutable, independently evaluated state. The graph never owns a sequence.
use super::*;

const HEADS: usize = 2;
const Q_HEADS: usize = 4;
const D: usize = 2;
const DV: usize = 3;
const CAP: usize = 64;

struct History {
    rows: usize,
    key: Vec<f32>,
    value: Vec<f32>,
}

impl History {
    fn random(rows: usize, seed: &mut u32) -> Self {
        let mut data = |width| {
            (0..HEADS * rows * width)
                .map(|_| {
                    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((*seed >> 24) as f32 - 128.) / 64.
                })
                .collect()
        };
        Self {
            rows,
            key: data(D),
            value: data(DV),
        }
    }

    fn append(&self, step: &Self) -> Self {
        let join = |a: &[f32], b: &[f32], width| {
            let mut data = Vec::new();
            for h in 0..HEADS {
                data.extend_from_slice(&a[h * self.rows * width..(h + 1) * self.rows * width]);
                data.extend_from_slice(&b[h * step.rows * width..(h + 1) * step.rows * width]);
            }
            data
        };
        Self {
            rows: self.rows + step.rows,
            key: join(&self.key, &step.key, D),
            value: join(&self.value, &step.value, DV),
        }
    }

    fn read(&self, queries: &[f32], causal: bool) -> Vec<f32> {
        let u = queries.len() / (Q_HEADS * D);
        let mut output = vec![];
        for (row, q) in queries.chunks_exact(D).enumerate() {
            let h = (row / u) / (Q_HEADS / HEADS);
            let visible = if causal {
                self.rows - u + row % u + 1
            } else {
                self.rows
            };
            let scores = (0..visible)
                .map(|j| {
                    let k = (h * self.rows + j) * D;
                    (q.iter()
                        .enumerate()
                        .map(|(d, x)| f64::from(*x) * f64::from(self.key[k + d]))
                        .sum::<f64>()
                        / (D as f64).sqrt())
                    .exp()
                })
                .collect::<Vec<_>>();
            let z = scores.iter().sum::<f64>();
            for d in 0..DV {
                output.push(
                    (scores
                        .iter()
                        .enumerate()
                        .map(|(j, s)| s * f64::from(self.value[(h * self.rows + j) * DV + d]))
                        .sum::<f64>()
                        / z) as f32,
                );
            }
        }
        output
    }
    fn tensors(&self) -> [Tensor; 2] {
        [
            Tensor::from_f32(&[1, HEADS, self.rows, D], &self.key).unwrap(),
            Tensor::from_f32(&[1, HEADS, self.rows, DV], &self.value).unwrap(),
        ]
    }
}

// The discarded candidate, the published child and a reader of their common
// parent are all live. A destructive append would corrupt at least one result.
fn branch_graph(old_reader: bool, encoding: StateEncoding) -> Result<Graph> {
    let mut g = builder();
    let p = g.symbol("past")?;
    let t = g.symbol("tokens")?;
    let u = g.symbol("queries")?;
    let nz = |n| NonZeroUsize::new(n).unwrap();
    let cache = g.kv_input(
        "kv",
        0,
        KvSpec {
            batch: 1.into(),
            heads: nz(HEADS),
            key_width: nz(D),
            value_width: nz(DV),
            capacity: nz(CAP),
        },
        p,
    )?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), Q_HEADS.into(), u, D.into()],
    )?;
    let mut step = |name, width: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), HEADS.into(), t, width.into()],
        )
    };
    let ka = step("ka", D)?;
    let va = step("va", DV)?;
    let kb = step("kb", D)?;
    let vb = step("vb", DV)?;
    let a = g.ops().kv_append(&cache, &ka, &va)?;
    let b = g.ops().kv_append(&cache, &kb, &vb)?;
    let r1 = g.ops().kv_attention(&q, &a, None)?;
    let r2 = g.ops().kv_attention(&q, &b, None)?;
    g.output("a", &r1)?;
    g.output("b", &r2)?;
    if old_reader {
        let mask = g.input("visible", DataType::Bool, vec![1.into(), 1.into(), u, p])?;
        let old = g.ops().kv_attention(&q, &cache, Some(&mask))?;
        g.output("old", &old)?;
    }
    g.kv_output(&cache, &b)?;
    Ok(g.finish_component_with_encoding(encoding)?.into_parts().0)
}

fn check_branches(graph: Graph, old_reader: bool) {
    let mut s = session(graph);
    let mut seed = 19;
    for (p, t, u) in [
        (0, 1, 1),
        (1, 2, 1),
        (7, 3, 2),
        (15, 2, 3),
        (16, 1, 2),
        (31, 4, 3),
        (61, 3, 1),
    ] {
        if old_reader && p < u {
            continue;
        }
        let parent = History::random(p, &mut seed);
        let a = History::random(t, &mut seed);
        let b = History::random(t, &mut seed);
        let q = History::random(u * Q_HEADS / HEADS, &mut seed).key;
        let query = Tensor::from_f32(&[1, Q_HEADS, u, D], &q).unwrap();
        let [pk, pv] = parent.tensors();
        let [ka, va] = a.tensors();
        let [kb, vb] = b.tensors();
        let mut inputs = vec![
            ("past_key_values.0.key", &pk),
            ("past_key_values.0.value", &pv),
            ("q", &query),
            ("ka", &ka),
            ("va", &va),
            ("kb", &kb),
            ("vb", &vb),
        ];
        let mask;
        if old_reader {
            let bits = (0..u * p)
                .map(|i| u8::from(i % p <= p - u + i / p))
                .collect::<Vec<_>>();
            mask = Tensor::from_raw(DataType::Bool, vec![1, 1, u, p], &bits).unwrap();
            inputs.push(("visible", &mask));
        }
        let aa = parent.append(&a);
        let bb = parent.append(&b);
        let mut expected = vec![aa.read(&q, false), bb.read(&q, false)];
        if old_reader {
            expected.push(parent.read(&q, true));
        }
        for _ in 0..2 {
            let result = s.run(&inputs).unwrap();
            assert_eq!(result.len(), expected.len() + 2);
            for (actual, want) in result.iter().zip(&expected) {
                assert_eq!(actual.shape, [1, Q_HEADS, u, DV]);
                for (x, y) in actual.to_vec_f32().iter().zip(want) {
                    assert!((x - y).abs() < 2e-5, "P={p}, T={t}, U={u}: {x} vs {y}");
                }
            }
            assert_eq!(result[expected.len()].to_vec_f32(), bb.key);
            assert_eq!(result[expected.len() + 1].to_vec_f32(), bb.value);
            assert_eq!(pk.to_vec_f32(), parent.key);
            assert_eq!(pv.to_vec_f32(), parent.value);
        }
    }
}

#[test]
fn append_forks_and_old_readers_match_immutable_reference() -> Result<()> {
    for old in [false, true] {
        check_branches(branch_graph(old, StateEncoding::Portable)?, old);
    }
    Ok(())
}
