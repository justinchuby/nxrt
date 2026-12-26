//! One padding row serves every query and head. Float masks carry additive
//! terms after score capping. Verify both against independent scalar scores.
#[path = "scores/chunk.rs"]
mod chunk;
#[path = "scores/coordinates.rs"]
mod coordinates;
#[path = "scores/normalizer.rs"]
mod normalizer;

use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility};

fn graph(dtype: DataType) -> anyhow::Result<Graph> {
    readers(dtype, 3, Some([1, 1]))
}

fn readers(dtype: DataType, queries: usize, axes: Option<[usize; 2]>) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 16,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), queries.into(), 2.into()],
    )?;
    let [h, u] = match axes {
        Some(axes) => axes.map(Into::into),
        None => [g.symbol("mask_heads")?, g.symbol("mask_queries")?],
    };
    let mask = if dtype == DataType::Int64 {
        let valid = g.input("mask", dtype, vec![1.into(), 4.into()])?;
        g.ops().kv_padding(&valid)?
    } else {
        g.input("mask", dtype, vec![1.into(), h, u, 4.into()])?
    };
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            left: Some(2),
            right: None,
        },
        scale: Some(0.25),
        softcap: Some(0.7),
    };
    let capped = past.attention_with_options(&mut g.ops(), &q, options, Some(&mask))?;
    let plain = past.attention(&mut g.ops(), &q, Some(&mask))?;
    g.output("capped", &capped)?;
    g.output("plain", &plain)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    Ok(nxrt_loader::load_model_ir_bytes(
        &bytes,
        &Default::default(),
    )?)
}

#[test]
fn one_padding_row_serves_distinct_readers_without_expansion() -> anyhow::Result<()> {
    for keep in [[1, 0, 1, 1], [0, 1, 1, 1], [1, 1, 0, 0], [0; 4]] {
        compare(DataType::Bool, keep)?;
        compare(DataType::Int64, keep)?;
    }
    Ok(())
}

#[test]
fn compact_additive_bias_is_borrowed_after_softcap() -> anyhow::Result<()> {
    compare(DataType::Float32, [1; 4])
}

#[test]
fn equal_size_head_and_query_masks_keep_their_axes_across_calls() -> anyhow::Result<()> {
    let cap = 8.try_into()?;
    for dtype in [DataType::Bool, DataType::Float32] {
        let graph = readers(dtype, 2, None)?;
        let counts = StoreCounts::chunks();
        let owner = KvOwner::with_store(cap, counts.observe(pool(6)?));
        let q = Tensor::zeros(DataType::Float32, vec![1, 2, 2, 2])?;
        for (paged, mut s) in [
            (true, session(graph.clone(), cpu()?, &owner)?),
            (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
            (true, projected(graph, owner)?),
        ] {
            let history = s.initial(
                "kv_tensor_0",
                [
                    Tensor::zeros(DataType::Float32, vec![1, 1, 4, 2])?,
                    Tensor::from_f32(&[1, 1, 4, 2], &[1., 1., 2., 1., 3., 1., 4., 1.])?,
                ],
            )?;
            for (heads, tokens, expected) in [
                (2, 1, [1., 1., 0., 0.]),
                (1, 2, [1., 0., 1., 0.]),
                (2, 2, [1., 0., 3., 4.]),
            ] {
                let shape = [1, heads, tokens, 4];
                let visible =
                    &[1u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1][..heads * tokens * 4];
                let mask = if dtype == DataType::Bool {
                    Tensor::from_raw(dtype, shape.to_vec(), visible)?
                } else {
                    let scores = visible
                        .iter()
                        .map(|&v| if v == 1 { 0.5 } else { f32::NEG_INFINITY })
                        .collect::<Vec<_>>();
                    Tensor::from_f32(&shape, &scores)?
                };
                let out = s.invoke(&[("q", &q), ("mask", &mask)], &[("kv_tensor_0", &history)])?;
                assert_eq!(s.has_tensor_projection(), !paged);
                for name in ["plain", "capped"] {
                    let mut want = expected;
                    // The last query sees only keys 1..=3 in the windowed reader.
                    if name == "capped" && tokens == 1 {
                        want[1] = 0.;
                    }
                    let want = want.map(|v| [v, f32::from(v != 0.)]).concat();
                    assert_eq!(
                        out.tensor(name)?.to_vec_f32(),
                        want,
                        "{name} {shape:?} {dtype:?} paged={paged}"
                    );
                }
            }
        }
        assert_eq!(counts.exported_bytes(), 0);
    }
    Ok(())
}

#[test]
fn additive_rows_borrow_the_declared_slice_and_validate_before_dispatch() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvHistory, KvScore, KvScoreKind, NativeKvInput};
    let g = readers(DataType::Float32, 2, None)?;
    let input = NativeKvInput {
        input: g.inputs()[0],
        capacity: 8.try_into()?,
    };
    let admitted =
        nxrt_ir::state::NativeStateGraph::new(g, &[input]).map_err(anyhow::Error::msg)?;
    let partition = admitted
        .partition_kv_rows()
        .expect("two readers of one history");
    let region = &partition.regions[0].0;
    assert_eq!(region.mask_inputs(), 1);
    assert_eq!(
        region
            .reader_options()
            .map(|rule| rule.score)
            .collect::<Vec<_>>(),
        [Some(KvScoreKind::Additive {
            shared_heads: false
        }); 2]
    );
    let history = KvHistory {
        batch: 1,
        heads: 1,
        key_width: 2,
        value_width: 2,
        length: 4,
    };
    let data = [0.5; 8];
    let rows = [("q", &[0.; 8][..])];
    for mask in [
        KvRowMask::Additive([1, 2, 1, 4], &data[..4]),
        KvRowMask::Additive([1, 1, 2, 4], &data[..7]),
        KvRowMask::Additive([1, 1, 1, 8], &data),
        KvRowMask::Additive([1, 4, 1, 4], &[0.; 16]),
        KvRowMask::Boolean([1, 2, 1, 4], &[1; 8]),
    ] {
        let args = KvRowInputs {
            rows: &rows,
            masks: &[("mask", mask)],
        };
        assert!(
            region.bind_chunk(history, 2.try_into()?, args).is_err(),
            "{mask:?}"
        );
    }
    let masks = [("mask", KvRowMask::Additive([1, 2, 1, 4], &data))];
    let bound = region
        .bind_chunk(
            history,
            2.try_into()?,
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )
        .map_err(anyhow::Error::msg)?;
    for reader in bound.queries() {
        let KvScore::Mask(KvRowMask::Additive([1, 2, 1, 4], borrowed)) = reader.score else {
            panic!("wrong mask")
        };
        assert!(std::ptr::eq(borrowed, &data[..]));
    }
    Ok(())
}

fn projected(graph: Graph, owner: KvOwner) -> anyhow::Result<InvocationSession> {
    use nxrt_ir::state::{NativeKvInput, lower_kv};
    use nxrt_session::state::TensorKvBinding;
    let input = graph.inputs()[0];
    let flat = lower_kv(
        graph,
        &[NativeKvInput {
            input,
            capacity: owner.capacity(),
        }],
    )
    .map_err(anyhow::Error::msg)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&flat.graph))?;
    let flat = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let past = [flat.inputs()[0], flat.inputs()[1]];
    Ok(InvocationSession::from_tensor_kv(
        flat,
        Arc::new(nxrt_loader::WeightStore::new()),
        cpu()?,
        &[TensorKvBinding {
            input: "kv_tensor_0",
            past,
            present: None,
            owner,
        }],
    )?)
}

fn compare(dtype: DataType, keep: [u8; 4]) -> anyhow::Result<()> {
    let graph = graph(dtype)?;
    let compact = dtype != DataType::Float32;
    let counts = StoreCounts::chunks();
    let cap = 8.try_into()?;
    let bias = [0.1, -0.3, 0.8, -0.2];
    let mask = if dtype == DataType::Int64 {
        Tensor::from_i64(&[1, 4], &keep.map(i64::from))?
    } else if compact {
        Tensor::from_raw(dtype, vec![1, 1, 1, 4], &keep)?
    } else {
        Tensor::from_f32(&[1, 1, 1, 4], &bias)?
    };
    let q = Tensor::from_f32(
        &[1, 2, 3, 2],
        &[1., 0., 1., 0., 1., 0., -1., 0., -1., 0., -1., 0.],
    )?;
    let keys = [-8., 2., 3., 7.];
    let owner = KvOwner::with_store(cap, counts.observe(pool(4)?));
    for (paged, mut s) in [
        (true, session(graph.clone(), cpu()?, &owner)?),
        (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
        (true, projected(graph, owner)?),
    ] {
        let history = s.initial(
            "kv_tensor_0",
            [
                Tensor::from_f32(&[1, 1, 4, 2], &keys.map(|k| [k, 0.]).concat())?,
                Tensor::from_f32(&[1, 1, 4, 2], &[0., 1., 1., 1., 2., 1., 3., 1.])?,
            ],
        )?;
        let out = s.invoke(&[("q", &q), ("mask", &mask)], &[("kv_tensor_0", &history)])?;
        assert_eq!(s.has_tensor_projection(), !paged);
        for name in ["capped", "plain"] {
            let capped = name == "capped";
            let values = out.tensor(name)?.to_vec_f32();
            assert_eq!(values.len(), 12);
            for (i, pair) in values.chunks_exact(2).enumerate() {
                let mut sum = 0.;
                let mut weight = 0.;
                let position = 1 + i % 3;
                for (j, k) in keys.iter().enumerate() {
                    if (compact && keep[j] == 0) || (capped && (j > position || j + 2 < position)) {
                        continue;
                    }
                    let dot = if i < 3 { *k } else { -*k };
                    let score = if capped {
                        0.7 * (dot * 0.25 / 0.7).tanh()
                    } else {
                        dot / 2f32.sqrt()
                    };
                    let w = (score + if compact { 0. } else { bias[j] }).exp();
                    sum += j as f32 * w;
                    weight += w;
                }
                if weight == 0. {
                    assert_eq!(pair, [0., 0.]);
                    continue;
                }
                assert!(
                    (pair[0] - sum / weight).abs() < 2e-5 && (pair[1] - 1.).abs() < 2e-5,
                    "{name} row {i} paged={paged}: {pair:?} vs {}",
                    sum / weight
                );
            }
        }
    }
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn per_head_bias_uses_the_live_version_after_reload_and_projection() -> anyhow::Result<()> {
    compare_linear(None)
}

#[test]
fn chronological_bias_keeps_original_indices_across_padding_and_holes() -> anyhow::Result<()> {
    for shape in [[1, 1], [2, 1], [1, 3], [2, 3]] {
        compare_linear(Some(shape))?;
    }
    Ok(())
}

fn compare_linear(axes: Option<[usize; 2]>) -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 16,
        max_inline_bytes: 256,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 2.into(), 3.into(), 2.into()],
    )?;
    let slopes = [-0.25f32, 0.5];
    let mask = if let Some([h, u]) = axes {
        let len = g.symbol("keys")?;
        Some(if [h, u] == [1, 1] {
            let visible = g.input("valid", DataType::Int64, vec![1.into(), len])?;
            g.ops().kv_padding(&visible)?
        } else {
            let queries = g.symbol("mask_rows")?;
            g.input(
                "valid",
                DataType::Bool,
                vec![1.into(), h.into(), queries, len],
            )?
        })
    } else {
        None
    };
    let bias = nxrt_mobius::nn::LinearDistanceBias::new(slopes.to_vec())?
        .for_history(&mut g.ops(), &past)?;
    let bias =
        nxrt_mobius::nn::PositionMaskValue::restrict_bias(&mut g.ops(), bias, mask.as_ref())?;
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let y = past.attention_with_options(&mut g.ops(), &q, options, Some(&bias))?;
    g.output("y", &y)?;
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    let counts = StoreCounts::chunks();
    let cap = 8.try_into()?;
    if axes.is_some() {
        use nxrt_ir::state::{KvScoreKind, NativeKvInput, NativeStateGraph};
        let root = NativeKvInput {
            input: graph.inputs()[0],
            capacity: cap,
        };
        let admitted = NativeStateGraph::new(graph.clone(), &[root]).map_err(anyhow::Error::msg)?;
        let part = admitted
            .partition_kv_rows()
            .expect("linear with visibility");
        let region = &part.regions[0].0;
        assert_eq!(region.mask_inputs(), 1);
        assert_eq!(
            region.reader_options().next().unwrap().score,
            Some(KvScoreKind::Linear {
                masked: true,
                shared_heads: false
            })
        );
        // A finite value still contributes softmax mass. The source
        // annotation and the rest of the recipe remain unchanged.
        let mut finite = graph.clone();
        let hidden = finite
            .nodes()
            .values()
            .find(|n| n.op_type == "Where")
            .unwrap()
            .inputs()[2]
            .unwrap();
        finite.set_initializer(
            hidden,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                vec![],
                (-1e4f32).to_le_bytes().to_vec(),
            ))),
        );
        assert!(NativeStateGraph::new(finite, &[root]).is_err());
    }
    let owner = KvOwner::with_store(cap, counts.observe(pool(8)?));
    let query = Tensor::zeros(DataType::Float32, vec![1, 2, 3, 2])?;
    for (paged, mut s) in [
        (true, session(graph.clone(), cpu()?, &owner)?),
        (false, session(graph.clone(), cpu()?, &KvOwner::dense(cap))?),
        (true, projected(graph, owner)?),
    ] {
        for len in [4, 6] {
            let shape = [1, 1, len, 2];
            let values = (0..len).flat_map(|j| [j as f32, 1.]).collect::<Vec<_>>();
            let history = s.initial(
                "kv_tensor_0",
                [
                    Tensor::zeros(DataType::Float32, shape.to_vec())?,
                    Tensor::from_f32(&shape, &values)?,
                ],
            )?;
            let keep = |row: usize, j: usize| match axes {
                None => true,
                Some([1, 1]) => j == 1 || j >= 3,
                Some(_) => row != 0 && !(row + j).is_multiple_of(3),
            };
            let mut feeds = vec![("q", &query)];
            let mask;
            if let Some([h, u]) = axes {
                mask = if [h, u] == [1, 1] {
                    Tensor::from_i64(
                        &[1, len],
                        &(0..len).map(|j| i64::from(keep(0, j))).collect::<Vec<_>>(),
                    )?
                } else {
                    Tensor::from_raw(
                        DataType::Bool,
                        vec![1, h, u, len],
                        &(0..h * u * len)
                            .map(|i| u8::from(keep(i / len, i % len)))
                            .collect::<Vec<_>>(),
                    )?
                };
                feeds.push(("valid", &mask));
            }
            let out = s.invoke(&feeds, &[("kv_tensor_0", &history)])?;
            assert_eq!(s.has_tensor_projection(), !paged);
            let y = out.tensor("y")?;
            assert_eq!(y.shape, [1, 2, 3, 2]);
            for (i, pair) in y.to_vec_f32().chunks_exact(2).enumerate() {
                let pos = len - 3 + i % 3;
                let mut sum = 0.;
                let mut norm = 0.;
                let row = axes.map_or(0, |[h, u]| (i / 3 % h) * u + (i % 3 % u));
                for key in (0..=pos).filter(|&j| keep(row, j)) {
                    let weight = (-slopes[i / 3] * (pos - key) as f32).exp();
                    sum += key as f32 * weight;
                    norm += weight;
                }
                if norm == 0. {
                    assert_eq!(pair, [0., 0.]);
                } else {
                    assert!((pair[0] - sum / norm).abs() < 2e-5 && (pair[1] - 1.).abs() < 2e-5);
                }
            }
        }
    }
    // Both the opaque graph and its recognized tensor export use the pages.
    assert_eq!(counts.exported_bytes(), 0);
    Ok(())
}

#[test]
fn shared_bias_on_a_private_append_keeps_each_readers_window_and_softcap() -> anyhow::Result<()> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 40,
        max_inline_bytes: 512,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let t = g.symbol("tokens")?;
    let mut row =
        |name, heads| g.input(name, DataType::Float32, vec![1.into(), heads, t, 2.into()]);
    let k = row("k", 1.into())?;
    let v = row("v", 1.into())?;
    let q = row("q", 2.into())?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    let bias =
        nxrt_mobius::nn::LinearDistanceBias::new(vec![0.75])?.for_history(&mut g.ops(), &next)?;
    for (name, left) in [("local", Some(1)), ("all", None)] {
        let options = KvAttentionOptions {
            visibility: KvVisibility {
                causal: true,
                left,
                right: None,
            },
            scale: Some(0.25),
            softcap: Some(0.7),
        };
        let y = next.attention_with_options(&mut g.ops(), &q, options, Some(&bias))?;
        g.output(name, &y)?;
    }
    let chunk = nxrt_mobius::nn::ChunkedAttentionMask::new(4)?.same_chunk_for_history(
        &mut g.ops(),
        &q,
        &next,
        None,
    )?;
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            left: Some(2),
            right: None,
        },
        scale: Some(0.5),
        softcap: Some(1.25),
    };
    let y = next.attention_with_options(&mut g.ops(), &q, options, Some(&chunk))?;
    g.output("chunk", &y)?;
    g.kv_state_output("next", &next)?;
    let g = g.finish()?;
    let cap = 16.try_into()?;
    let counts = StoreCounts::chunks();
    let store = pool(16)?;
    let owner = KvOwner::with_store(cap, counts.observe(store.clone()));
    let mut paged = session(g.clone(), cpu()?, &owner)?;
    let mut dense = session(g.clone(), cpu()?, &KvOwner::dense(cap))?;
    let mut a = paged.empty("kv_tensor_0")?;
    let mut b = dense.empty("kv_tensor_0")?;
    for (index, n) in [3, 2, 1].into_iter().enumerate() {
        let keys = (0..n)
            .flat_map(|i| [i as f32 * 5. - index as f32, 1.])
            .collect::<Vec<_>>();
        let k = Tensor::from_f32(&[1, 1, n, 2], &keys)?;
        let v = Tensor::from_f32(
            &[1, 1, n, 2],
            &keys.iter().rev().copied().collect::<Vec<_>>(),
        )?;
        let q = Tensor::from_f32(
            &[1, 2, n, 2],
            &[[1., 2.].repeat(n), [-2., 0.].repeat(n)].concat(),
        )?;
        let feeds = [("q", &q), ("k", &k), ("v", &v)];
        let actual = paged.invoke(&feeds, &[("kv_tensor_0", &a)])?;
        let expected = dense.invoke(&feeds, &[("kv_tensor_0", &b)])?;
        for name in ["local", "all", "chunk"] {
            let got = actual.tensor(name)?;
            let want = expected.tensor(name)?;
            assert_eq!(got.shape, want.shape);
            for (x, y) in got.to_vec_f32().iter().zip(want.to_vec_f32()) {
                assert!((x - y).abs() < 2e-5, "{name} step {index}: {x} vs {y}");
            }
        }
        a = actual.state("next")?.clone();
        b = expected.state("next")?.clone();
    }
    assert_eq!(a.history()?.length, 6);
    assert!(!paged.has_tensor_projection());
    assert_eq!(counts.calls(), (1, 0, 3));
    assert_eq!(counts.exported_bytes(), 0);
    // No reader may swallow an observable intermediate.
    for producer in ["KVRead", "Mul", "Equal"] {
        let mut exposed = g.clone();
        let id = exposed
            .nodes()
            .values()
            .find(|n| n.op_type == producer)
            .unwrap()
            .outputs()[0]
            .unwrap();
        exposed.add_output(id);
        let session = session(exposed, cpu()?, &owner)?;
        assert!(session.row_provider().is_none(), "{producer}");
    }
    Ok(())
}

#[test]
fn requested_score_stage_survives_projection_without_present_outputs() -> anyhow::Result<()> {
    use nxrt_ir::state::KvScoreMode;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(8.try_into()?, counts.observe(pool(4)?));
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 4,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 1.into(), 2.into(), 2.into()],
    )?;
    let options = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            ..Default::default()
        },
        scale: Some(0.5),
        softcap: Some(1.),
    };
    let modes = [
        KvScoreMode::Raw,
        KvScoreMode::Capped,
        KvScoreMode::Masked,
        KvScoreMode::Probabilities,
    ];
    for (i, mode) in modes.into_iter().enumerate() {
        let [y, scores] = past.attention_with_scores(&mut g.ops(), &q, options, None, mode)?;
        g.output(&format!("y{i}"), &y)?;
        g.output(&format!("s{i}"), &scores)?;
    }
    let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&g.finish()?))?;
    let graph = nxrt_loader::load_model_ir_bytes(&bytes, &Default::default())?;
    for mut s in [
        session(graph.clone(), cpu()?, &owner)?,
        projected(graph, owner)?,
    ] {
        assert!(s.row_provider().is_none());
        let matrix = |values: &[f32]| Tensor::from_f32(&[1, 1, 2, 2], values);
        let prior = s.initial(
            "kv_tensor_0",
            [matrix(&[2., 0., -2., 0.])?, matrix(&[1., 0., 0., 1.])?],
        )?;
        let query = matrix(&[1., 0., -1., 0.])?;
        let out = s.invoke(&[("q", &query)], &[("kv_tensor_0", &prior)])?;
        let cap = 1f32.tanh();
        let a = 1. / (1. + (2. * cap).exp());
        let probs = [1., 0., a, 1. - a];
        let expected = [
            [1., -1., -1., 1.],
            [cap, -cap, -cap, cap],
            [cap, f32::NEG_INFINITY, -cap, cap],
            probs,
        ];
        for (i, stage) in expected.into_iter().enumerate() {
            for (name, want) in [("y", probs), ("s", stage)] {
                let tensor = out.tensor(&format!("{name}{i}"))?;
                assert_eq!(tensor.shape, [1, 1, 2, 2]);
                for (actual, expected) in tensor.to_vec_f32().into_iter().zip(want) {
                    assert!(
                        actual == expected || (actual - expected).abs() < 1e-6,
                        "{name}{i}: {actual} vs {expected}"
                    );
                }
            }
        }
    }
    assert_eq!(counts.exported_bytes(), 64);
    Ok(())
}

#[test]
fn never_infer_a_full_cache_from_a_different_extent() -> anyhow::Result<()> {
    use nxrt_ir::state::{KvBinding, NativeKvInput, lower_kv, recognize_kv};
    let g = graph(DataType::Bool)?;
    let input = g.inputs()[0];
    let capacity = 8.try_into()?;
    let flat = lower_kv(g, &[NativeKvInput { input, capacity }]).map_err(anyhow::Error::msg)?;
    let binding = KvBinding {
        past: flat.ports[&input],
        present: None,
        capacity,
    };
    let mut graph = flat.graph;
    assert!(recognize_kv(&graph, &[binding]).is_some());
    let id = graph
        .nodes()
        .iter()
        .find(|(_, n)| {
            n.op_type == "Shape" && n.attr("start").and_then(nxrt_ir::Attribute::as_int) == Some(2)
        })
        .unwrap()
        .0;
    // Returning the head count instead of L is well typed but changes the frontier.
    let mut node = graph.node_mut(id);
    node.attributes_mut()
        .insert("start".into(), nxrt_ir::Attribute::Int(1));
    node.attributes_mut()
        .insert("end".into(), nxrt_ir::Attribute::Int(2));
    assert!(recognize_kv(&graph, &[binding]).is_none());
    Ok(())
}

#[test]
fn long_chunk_reuses_one_length_vector_for_two_windows() -> anyhow::Result<()> {
    const L: usize = 8192;
    const U: usize = 32;
    let counts = StoreCounts::chunks();
    let owner = KvOwner::with_store(L.try_into()?, counts.observe(pool(L / 2)?));
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 2,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("kv_tensor_0")?;
    let q = g.input(
        "q",
        DataType::Float32,
        vec![1.into(), 1.into(), U.into(), 2.into()],
    )?;
    for (name, left) in [("self_only", 0), ("local", 3)] {
        let options = KvAttentionOptions {
            visibility: KvVisibility {
                causal: true,
                left: Some(left),
                right: None,
            },
            ..Default::default()
        };
        let y = past.attention_with_options(&mut g.ops(), &q, options, None)?;
        g.output(name, &y)?;
    }
    let graph = g.finish()?;
    let input = graph.inputs()[0];
    let flat = nxrt_ir::state::lower_kv(
        graph.clone(),
        &[nxrt_ir::state::NativeKvInput {
            input,
            capacity: owner.capacity(),
        }],
    )
    .map_err(anyhow::Error::msg)?;
    // Two Attention nodes share exactly two Shape slices and one Expand.
    assert_eq!(flat.graph.num_nodes(), 5);
    assert_eq!(flat.graph.inputs().len(), 3);
    assert_eq!(
        flat.graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Attention" && node.inputs()[3].is_none())
            .count(),
        2
    );
    let query = Tensor::zeros(DataType::Float32, vec![1, 1, U, 2])?;
    let native = session(graph.clone(), cpu()?, &owner)?;
    let values = (0..L).flat_map(|i| [i as f32, 1.]).collect::<Vec<_>>();
    let prior = native.initial(
        "kv_tensor_0",
        [
            Tensor::zeros(DataType::Float32, vec![1, 1, L, 2])?,
            Tensor::from_f32(&[1, 1, L, 2], &values)?,
        ],
    )?;
    for mut s in [native, projected(graph, owner)?] {
        let result = s.invoke(&[("q", &query)], &[("kv_tensor_0", &prior)])?;
        assert!(!s.has_tensor_projection());
        for (name, delta) in [("self_only", 0.), ("local", 1.5)] {
            for (i, row) in result
                .tensor(name)?
                .to_vec_f32()
                .chunks_exact(2)
                .enumerate()
            {
                assert_eq!(row, [(L - U + i) as f32 - delta, 1.]);
            }
        }
    }
    assert_eq!(counts.exported_bytes(), 0);
    assert_eq!(prior.history()?.length, L);
    Ok(())
}
