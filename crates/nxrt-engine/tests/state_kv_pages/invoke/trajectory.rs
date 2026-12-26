//! Cross the graph boundary in either direction, including after a branch.
//! The oracle stores one token at a time and never calls a runtime kernel.
use super::*;
use nxrt_ir::state::{NativeKvInput, NativeStateGraph};
use nxrt_session::state::TensorKvBinding;
use rand::{Rng, SeedableRng, rngs::StdRng};

const CAPACITY: usize = 9;

fn sessions_for_history(owner: KvOwner) -> anyhow::Result<[InvocationSession; 2]> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 3,
        max_inline_bytes: 0,
    });
    let bank = g.kv_state_input("kv_tensor_0")?;
    let t = g.symbol("rows")?;
    let length = g.symbol("length")?;
    let mut input = |name, heads: usize, width: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), heads.into(), t, width.into()],
        )
    };
    let q = input("q", 4, 2)?;
    let k = input("k", 2, 2)?;
    let v = input("v", 2, 3)?;
    let mask = g.input("mask", DataType::Bool, vec![1.into(), 1.into(), t, length])?;
    let mut op = g.ops();
    let next = bank.append(&mut op, &k, &v)?;
    let partial = next.attention(&mut op, &q, Some(&mask))?;
    let all = next.attention(&mut op, &q, None)?;
    g.kv_state_output("next", &next)?;
    g.output("partial", &partial)?;
    g.output("all", &all)?;
    let g = g.finish()?;
    let (input, output) = (g.inputs()[0], g.outputs()[0]);
    let native = session(g.clone(), cpu()?, &owner)?;
    let flat = NativeStateGraph::new(
        g,
        &[NativeKvInput {
            input,
            capacity: owner.capacity(),
        }],
    )
    .and_then(|graph| graph.lower())
    .map_err(anyhow::Error::msg)?;
    let paired = InvocationSession::from_tensor_kv(
        flat.graph,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[TensorKvBinding {
            input: "kv_tensor_0",
            past: flat.kv_ports[&input],
            present: Some(("next", flat.kv_ports[&output])),
            owner,
        }],
    )?;
    assert!(native.row_provider().is_some() && paired.row_provider().is_some());
    Ok([native, paired])
}

#[derive(Clone)]
struct Token {
    key: [[f32; 2]; 2],
    value: [[f32; 3]; 2],
}

fn fields(history: &[Token]) -> anyhow::Result<[Tensor; 2]> {
    let mut keys = Vec::new();
    let mut values = Vec::new();
    for head in 0..2 {
        for token in history {
            keys.extend(token.key[head]);
            values.extend(token.value[head]);
        }
    }
    Ok([
        Tensor::from_f32(&[1, 2, history.len(), 2], &keys)?,
        Tensor::from_f32(&[1, 2, history.len(), 3], &values)?,
    ])
}

fn check(value: &StateValue, expected: &[Token]) -> anyhow::Result<()> {
    assert_eq!(value.history()?.length, expected.len());
    for (actual, reference) in value.export()?.iter().zip(fields(expected)?) {
        assert_eq!(actual.shape, reference.shape);
        assert_eq!(actual.as_bytes(), reference.as_bytes());
    }
    Ok(())
}

// Scores are bounded by sqrt(2), so a direct FP64 exp and weighted mean
// do not need the kernel's softmax implementation or reduction order.
fn attention(history: &[Token], queries: &[[f32; 2]], mask: Option<&[u8]>) -> Vec<f64> {
    let mut out = Vec::new();
    for (head, group) in queries.chunks_exact(queries.len() / 4).enumerate() {
        let kv = head / 2;
        for (row, q) in group.iter().enumerate() {
            let mut numerator = [0.; 3];
            let mut denominator = 0.;
            for (i, token) in history.iter().enumerate() {
                if mask.is_some_and(|m| m[row * history.len() + i] == 0) {
                    continue;
                }
                let k = token.key[kv];
                let score = f64::from(q[0]) * f64::from(k[0]) + f64::from(q[1]) * f64::from(k[1]);
                let weight = (score / std::f64::consts::SQRT_2).exp();
                denominator += weight;
                for (acc, v) in numerator.iter_mut().zip(token.value[kv]) {
                    *acc += weight * f64::from(v);
                }
            }
            assert!(denominator > 0.);
            out.extend(numerator.map(|x| x / denominator));
        }
    }
    out
}

fn advance(
    sessions: &mut [InvocationSession; 2],
    store: &PagedKvStore,
    counts: &StoreCounts,
    rng: &mut StdRng,
    (base, history): &(StateValue, Vec<Token>),
    selected: usize,
) -> anyhow::Result<Option<(StateValue, Vec<Token>)>> {
    let past = history.len();
    let width = match past {
        0 | CAPACITY => 1,
        1 => 2,
        _ => rng.random_range(1..=3.min(CAPACITY - past)),
    };
    let mut sample = || rng.random_range(-1f32..1.);
    let tokens: Vec<_> = (0..width)
        .map(|_| Token {
            key: std::array::from_fn(|_| [sample(), sample()]),
            value: std::array::from_fn(|_| [sample(), sample(), sample()]),
        })
        .collect();
    let queries: Vec<_> = (0..4 * width).map(|_| [sample(), sample()]).collect();
    let q = Tensor::from_f32(&[1, 4, width, 2], queries.as_flattened())?;
    let [k, v] = fields(&tokens)?;
    let length = past + width;
    let mut visible: Vec<_> = (0..width * length)
        .map(|_| u8::from(rng.random::<bool>()))
        .collect();
    for row in visible.chunks_exact_mut(length) {
        row[rng.random_range(0..length)] = 1;
    }
    let mask_shape = vec![1, 1, width, length];
    let mask = Tensor::from_raw(DataType::Bool, mask_shape.clone(), &visible)?;

    let mut invalid = visible.clone();
    invalid[(width - 1) * length..].fill(0);
    let hidden = Tensor::from_raw(DataType::Bool, mask_shape, &invalid)?;
    let mut expected = history.clone();
    expected.extend(tokens);
    let mut children = Vec::new();
    let feeds = |m| [("q", &q), ("k", &k), ("v", &v), ("mask", m)];
    for s in sessions {
        let pages = store.live_page_counts()?;
        let before = counts.calls();
        let states = [("kv_tensor_0", base)];
        // Previous calls never supply an implicit version. Neither rejection
        // may stage a child or export the parent on the multi-row route.
        let missing = s.invoke(&feeds(&mask), &[]).err().unwrap();
        assert!(
            missing
                .to_string()
                .contains("missing input \"kv_tensor_0\""),
            "{missing}"
        );
        let overflow = past == CAPACITY;
        let rejected = if overflow { &mask } else { &hidden };
        let error = s.invoke(&feeds(rejected), &states).err().unwrap();
        let reason = if overflow {
            "exceeds capacity"
        } else {
            "visible key"
        };
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(counts.calls(), before);
        assert_eq!(store.live_page_counts()?, pages);
        if overflow {
            continue;
        }
        let (imports, exports, appends) = before;
        let results = s.invoke(&feeds(&mask), &states)?;
        if width == 1 {
            assert_eq!(counts.calls(), (imports, exports, appends + 1));
        }
        for (name, filter) in [("partial", Some(visible.as_slice())), ("all", None)] {
            let tensor = results.tensor(name)?;
            assert_eq!(tensor.shape, [1, 4, width, 3]);
            let reference = attention(&expected, &queries, filter);
            let values = tensor.to_vec_f32();
            assert_eq!(reference.len(), values.len());
            for (i, (actual, target)) in values.into_iter().zip(reference).enumerate() {
                assert!(
                    (f64::from(actual) - target).abs() < 2e-5,
                    "{name}[{i}] P={past} T={width}: {actual} vs {target}"
                );
            }
        }
        let child = results.state("next")?;
        check(child, &expected)?;
        children.push(child.clone());
    }
    check(base, history)?;

    Ok(if past == CAPACITY {
        None
    } else {
        Some((children.swap_remove(selected), expected))
    })
}

#[test]
fn randomized_cross_session_histories_match_scalar_attention() -> anyhow::Result<()> {
    let store = PagedKvStore::new(PagedKvCache::new_with_layer_tensor_configs(
        2,
        KvDType::F32,
        vec![nxrt_kv::LayerTensorConfig::with_widths(2, 2, 3)],
        64,
    ))?;
    let counts = Arc::new(StoreCounts::default());
    let owner = KvOwner::with_store(CAPACITY.try_into()?, counts.observe(store.clone()));
    let mut sessions = sessions_for_history(owner)?;
    let empty = sessions[0].empty("kv_tensor_0")?;
    let mut rng = StdRng::seed_from_u64(4200);

    for trial in 0..4 {
        let mut versions = vec![(empty.clone(), Vec::new())];
        let mut grow = |versions: &mut Vec<(StateValue, Vec<Token>)>| -> anyhow::Result<()> {
            while let Some(next) = advance(
                &mut sessions,
                &store,
                &counts,
                &mut rng,
                versions.last().unwrap(),
                (versions.len() + trial) % 2,
            )? {
                versions.push(next);
            }
            Ok(())
        };
        grow(&mut versions)?;
        // Keep every original version live while growing a second branch
        // from an interior cut, then recheck all retained bytes.
        let cut = 1 + trial % (versions.len() - 2);
        let mut branch = versions[..=cut].to_vec();
        grow(&mut branch)?;
        for (version, history) in versions.iter().chain(&branch) {
            check(version, history)?;
        }
    }
    assert_eq!(store.live_page_counts()?, (0, 0));
    Ok(())
}
