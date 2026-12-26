//! Two flattened queries read different live prefixes of the same frozen fork.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvVisibility, NativeKvInput};

fn region_with(left: [Option<i64>; 2], scale: [f32; 2]) -> anyhow::Result<KvRowRegion> {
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
            softcap: Some(1.),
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
    mixed: bool,
    bound: bool,
) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let original = append(&cpu, &head, 1.)?;
    let rule = if mixed {
        [Some(1), Some(0)]
    } else {
        [Some(1); 2]
    };
    let region = region_with(rule, [0.25; 2])?;
    let placement = match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let mut reader = if bound {
        store.compile_bound_rows(LAYOUT, region, placement, 1024, false)?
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
        let [a, b] = [[1f32, 3.], [3., 9.]][i];
        let weight = |x: f32| (x * 0.25).tanh().exp();
        for (index, context) in contexts.iter().enumerate() {
            let mean = (a + b) * 0.5;
            let scaled = (a * weight(a) + b * weight(b)) / (weight(a) + weight(b));
            let [x, y] = if mixed && index == 1 {
                [b, b]
            } else {
                [mean, scaled]
            };
            assert_eq!(context.len(), 4);
            for (actual, expected) in context.iter().zip([x, -x, y, -y]) {
                assert!(
                    (actual - expected).abs() < 3e-5,
                    "row {i}, reader {index}: {context:?} vs {x}, {y}"
                );
            }
        }
    }
    // Two readers share one INT64 per position. Different intervals
    // need separate Boolean rows in the same compiled program.
    let stats = reader
        .binding_transfers()
        .collect::<std::collections::HashMap<_, _>>();
    if !bound {
        assert!(stats.is_empty());
    } else if mixed {
        assert_eq!(stats["mask"].host_upload_bytes, 4 * 32);
        assert!(!stats.contains_key("lengths"));
    } else {
        assert_eq!(stats["lengths"].host_upload_bytes, 2 * 8);
        assert!(!stats.contains_key("mask"));
    }
    Ok(())
}

#[test]
fn compact_prefixes_and_distinct_windows_preserve_scores() -> anyhow::Result<()> {
    check(None, false, false)?;
    check(None, false, true)?;
    check(None, true, true)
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
fn incompatible_score_rules_decline_before_dispatch() -> anyhow::Result<()> {
    let (store, _) = setup()?;
    let region = region_with([None; 2], [0.25, 0.5])?;
    let error = store
        .compile_bound_rows(LAYOUT, region, InferenceSession::builder(), 1024, false)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("agree on scale and softcap"),
        "{error:#}"
    );
    Ok(())
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_compact_prefixes_preserve_window_and_scores() -> anyhow::Result<()> {
    let ep = metal()?;
    check(Some(ep.clone()), false, false)?;
    check(Some(ep.clone()), false, true)?;
    check(Some(ep), true, true)
}
