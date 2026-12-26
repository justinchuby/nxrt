//! Two flattened queries read different live prefixes of the same frozen fork.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility, NativeKvInput};

fn region_with(
    left: [Option<i64>; 2],
    scale: [f32; 2],
    caps: [Option<f32>; 2],
) -> anyhow::Result<KvRowRegion> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 3,
        max_inline_bytes: 0,
    });
    let past = g.kv_state_input("history")?;
    let mut row = |name, heads: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), heads.into(), 1.into(), 2.into()],
        )
    };
    let q = row("q", 2)?;
    let k = row("k", 1)?;
    let v = row("v", 1)?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    for i in 0..2 {
        let rule = KvAttentionOptions {
            visibility: KvVisibility {
                causal: true,
                left: left[i],
                right: None,
            },
            scale: Some(scale[i]),
            softcap: caps[i],
        };
        let y = next.attention_with_options(&mut g.ops(), &q, rule, None)?;
        g.output(&format!("y{i}"), &y)?;
    }
    g.kv_state_output("next", &next)?;
    let graph = g.finish()?;
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 64.try_into()?,
    };
    Ok(KvRowRegion::native(&graph, input)
        .map_err(anyhow::Error::msg)?
        .expect("two aligned readers"))
}

fn check(
    plugin: Option<Arc<PluginExecutionProvider>>,
    left: [Option<i64>; 2],
    scales: [f32; 2],
    caps: [Option<f32>; 2],
    bound: bool,
) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let original = append(&cpu, &head, 1.)?;
    let region = region_with(left, scales, caps)?;
    let placement = match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let distinct = left[0] != left[1] || scales[0] != scales[1] || caps[0] != caps[1];
    let mut reader = if bound {
        // Two pools, block table, shared lengths, one Q and one or two outputs.
        let limit = 768 + 16 + 16 + 32 + if distinct { 64 } else { 32 };
        store.compile_bound_rows(LAYOUT, region, placement, limit, false)?
    } else {
        store
            .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
            .compile_rows(region, placement)?
    };
    if plugin.is_some() {
        assert!(
            reader.graph().num_nodes() > 0
                && reader.graph().nodes().values().all(is_plugin_fused_node)
        );
    }
    let rows = [3., 9.].map(|x| [x, 1.]);
    let values = [3., 9.].map(|x| [x, -x]);
    let feeds: [_; 2] = std::array::from_fn(|i| {
        [
            ("q", &[0., 0., 1., 0.][..]),
            ("k", &rows[i]),
            ("v", &values[i]),
        ]
    });
    let (chunks, _) = reader.stage_chunks([(
        reserve(&head),
        feeds.each_ref().map(|r| KvRowInputs::unmasked(r)),
    )])?;
    assert_eq!(&head.version()?, original.version());
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].contexts().len(), 2);
    for (i, contexts) in chunks[0].contexts().iter().enumerate() {
        assert_eq!(contexts.len(), 2);
        let history = &[1f32, 3., 9.][..i + 2];
        for (index, context) in contexts.iter().enumerate() {
            let start = left[index].map_or(0, |n| (i + 1).saturating_sub(n as usize));
            let visible = &history[start..];
            let weight = |v: f32| {
                let score = v * scales[index];
                caps[index]
                    .map_or(score, |cap| cap * (score / cap).tanh())
                    .exp()
            };
            let x = visible.iter().sum::<f32>() / visible.len() as f32;
            let y = visible.iter().map(|&v| v * weight(v)).sum::<f32>()
                / visible.iter().map(|&v| weight(v)).sum::<f32>();
            assert_eq!(context.len(), 4);
            for (actual, expected) in context.iter().zip([x, -x, y, -y]) {
                assert!(
                    (actual - expected).abs() < 3e-5,
                    "row {i}, reader {index}: {context:?} vs {x}, {y}"
                );
            }
        }
    }
    // Two readers share one INT64 per position even across different windows.
    let stats = reader
        .binding_transfers()
        .collect::<std::collections::HashMap<_, _>>();
    if !bound {
        assert!(stats.is_empty());
    } else {
        assert_eq!(stats["lengths"].host_upload_bytes, 2 * 8);
        assert!(!stats.contains_key("mask"));
        if distinct {
            assert_eq!(stats["q"].host_upload_bytes, 32);
            assert!(!stats.contains_key("q1"));
            assert_eq!(stats["context1"].host_download_bytes, 32);
        } else {
            assert_eq!(stats["q"].host_upload_bytes, 64);
            assert!(!stats.contains_key("context1"));
        }
    }
    Ok(())
}

#[test]
fn compact_prefixes_and_distinct_windows_preserve_scores() -> anyhow::Result<()> {
    exercise_policies(None)
}

fn exercise_policies(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    for bound in [false, true] {
        for (left, scales, caps) in [
            ([Some(1); 2], [0.25; 2], [Some(1.); 2]),
            ([Some(1), Some(0)], [0.25; 2], [Some(1.); 2]),
            ([None; 2], [0.25, 0.5], [Some(1.), None]),
            ([None, Some(1)], [0.25, 0.5], [None, Some(2.)]),
        ] {
            check(plugin.clone(), left, scales, caps, bound)?;
        }
    }
    Ok(())
}

#[test]
fn replica_declines_head_visibility_and_additive_scores_before_dispatch() -> anyhow::Result<()> {
    let (store, _) = setup()?;
    for (dtype, heads) in [(DataType::Bool, 2), (DataType::Float32, 1)] {
        let mut graph = fixture_with_masks(16, 2, [Some("visible"), None])?;
        let id = *graph
            .inputs()
            .iter()
            .find(|&&id| graph.value(id).name.as_deref() == Some("visible"))
            .unwrap();
        graph.value_mut(id).set_dtype(dtype);
        graph.value_mut(id).set_dim(1, heads.into());
        let proof = KvRowRegion::probe(&graph, fixture_binding(&graph, 16))
            .expect("valid CPU score operand");
        let error = store
            .compile_bound_rows(LAYOUT, proof, InferenceSession::builder(), 1024, false)
            .err()
            .expect("unsupported replica score operand");
        assert!(
            error.to_string().contains("head-shared Boolean"),
            "{error:#}"
        );
        assert_eq!(store.live_page_counts()?, (0, 0));
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_compact_prefixes_preserve_window_and_scores() -> anyhow::Result<()> {
    exercise_policies(Some(metal()?))
}
