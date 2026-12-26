//! Chunk membership uses logical key indices, independent of storage pages.
use super::*;
use nxrt_ir::state::{KvScoreKind, NativeKvInput, NativeStateGraph};
use nxrt_mobius::nn::ChunkedAttentionMask;

#[derive(Clone, Copy, PartialEq)]
enum Visibility {
    All,
    Padding,
    Vector,
}

fn model(visibility: Visibility, causal: bool) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 40,
        max_inline_bytes: 512,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let u = g.symbol("query")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), u, 2.into()],
    )?;
    let keep = if visibility != Visibility::All {
        let l = g.symbol("length")?;
        Some(if visibility == Visibility::Vector {
            g.input("valid", DataType::Bool, vec![l])?
        } else {
            let valid = g.input("valid", DataType::Int64, vec![1.into(), l])?;
            g.ops().kv_padding(&valid)?
        })
    } else {
        None
    };
    let chunks = ChunkedAttentionMask::new(3)?.same_chunk_for_history(
        &mut g.ops(),
        &q,
        &past,
        keep.as_ref(),
    )?;
    for (name, mask) in [("local", Some(&chunks)), ("global", None)] {
        let options = KvAttentionOptions {
            visibility: KvVisibility {
                causal,
                ..Default::default()
            },
            ..Default::default()
        };
        let y = past.attention_with_options(&mut g.ops(), &q, options, mask)?;
        g.output(name, &y)?;
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn chunked_and_global_readers_share_untrimmed_pages() -> anyhow::Result<()> {
    let cap = 16.try_into()?;
    for (visibility, causal) in [Visibility::All, Visibility::Padding, Visibility::Vector]
        .into_iter()
        .flat_map(|v| [(v, true), (v, false)])
    {
        let graph = model(visibility, causal)?;
        let padding = visibility != Visibility::All;
        let root = NativeKvInput {
            input: graph.inputs()[0],
            capacity: cap,
        };
        let plan = NativeStateGraph::new(graph.clone(), &[root]).map_err(anyhow::Error::msg)?;
        let part = plan.partition_kv_rows().expect("compact chunk rule");
        let region = &part.regions[0].0;
        assert_eq!(region.mask_inputs(), usize::from(padding));
        let size = 3.try_into()?;
        let kind = if padding {
            KvScoreKind::MaskedChunk {
                size,
                shared_heads: true,
            }
        } else {
            KvScoreKind::SameChunk { size }
        };
        assert_eq!(
            region.reader_options().map(|r| r.score).collect::<Vec<_>>(),
            [Some(kind), None]
        );
        let counts = StoreCounts::chunks();
        let owner = KvOwner::with_store(cap, counts.observe(pool(16)?));
        for (paged, mut s) in [
            (true, session(graph.clone(), cpu()?, &owner)?),
            (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
            (true, projected(graph, owner)?),
        ] {
            for (len, rows) in [(8usize, 7usize), (10, 1), (9, 3), (2, 6)] {
                let values = (0..len).flat_map(|i| [i as f32, 1.]).collect::<Vec<_>>();
                let prefix = s.initial(
                    "kv_tensor_0",
                    [
                        Tensor::zeros(DataType::Float32, vec![1, 1, len, 2])?,
                        Tensor::from_f32(&[1, 1, len, 2], &values)?,
                    ],
                )?;
                let q = Tensor::zeros(DataType::Float32, vec![1, 2, rows, 2])?;
                let visible = |j: usize| !padding || !matches!(j, 1 | 3 | 4 | 7);
                let validity = |n| {
                    if visibility == Visibility::Vector {
                        Tensor::from_raw(
                            DataType::Bool,
                            vec![n],
                            &(0..n).map(|j| u8::from(visible(j))).collect::<Vec<_>>(),
                        )
                    } else {
                        Tensor::from_i64(
                            &[1, n],
                            &(0..n).map(|j| i64::from(visible(j))).collect::<Vec<_>>(),
                        )
                    }
                };
                let valid = validity(len)?;
                let mut feeds = vec![("q", &q)];
                if padding {
                    let short = validity(len - 1)?;
                    assert!(
                        s.invoke(&[("q", &q), ("valid", &short)], &[("kv_tensor_0", &prefix)])
                            .is_err()
                    );
                    feeds.push(("valid", &valid));
                }
                let out = s.invoke(&feeds, &[("kv_tensor_0", &prefix)])?;
                assert_eq!(s.has_tensor_projection(), !paged);
                for (name, local) in [("local", true), ("global", false)] {
                    let y = out.tensor(name)?;
                    assert_eq!(y.shape, [1, 2, rows, 2]);
                    for (i, pair) in y.to_vec_f32().chunks_exact(2).enumerate() {
                        let q = len as i64 - rows as i64 + (i % rows) as i64;
                        let keys = (0..len).filter(|&j| {
                            (!causal || j as i64 <= q)
                                && (!local || (j as i64 / 3 == q / 3 && visible(j)))
                        });
                        let mut n = 0;
                        let mut sum = 0;
                        for j in keys {
                            n += 1;
                            sum += j;
                        }
                        if n == 0 {
                            assert_eq!(pair, [0., 0.]);
                        } else {
                            assert!(
                                (pair[0] - sum as f32 / n as f32).abs() < 1e-5
                                    && (pair[1] - 1.).abs() < 1e-5,
                                "{name} at {q} got {pair:?}"
                            );
                        }
                    }
                }
                assert_eq!(prefix.history()?.length, len);
            }
        }
        assert_eq!(counts.exported_bytes(), 0);
    }
    Ok(())
}

#[test]
fn chunk_proof_requires_exact_lengths_and_equal_divisors() -> anyhow::Result<()> {
    let g = model(Visibility::All, true)?;
    let root = NativeKvInput {
        input: g.inputs()[0],
        capacity: 16.try_into()?,
    };
    for (name, index) in [("Sub", 1), ("Div", 1)] {
        let mut bad = g.clone();
        let id = bad
            .nodes()
            .iter()
            .find(|(_, n)| n.op_type == name)
            .unwrap()
            .0;
        let input = if name == "Sub" {
            bad.node(id).inputs()[0]
        } else {
            bad.nodes()
                .values()
                .find(|n| n.op_type == "Range")
                .unwrap()
                .inputs()[2]
        };
        bad.replace_input(id, index, input);
        assert!(NativeStateGraph::new(bad, &[root]).is_err());
    }
    Ok(())
}
