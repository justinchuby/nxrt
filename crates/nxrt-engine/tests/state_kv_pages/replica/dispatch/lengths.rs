//! Two flattened queries read different live prefixes of the same frozen fork.
use super::*;
use nxrt_ir::state::{KvAttentionOptions, KvRangeMask, KvVisibility, NativeKvInput};

const EDGE: usize = 32 * 1024;

#[test]
fn staged_append_keeps_the_write_cut_independent_of_reader_lengths() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let pin = append(&cpu, &head, 1.)?;
    let g = fixture_with_length()?;
    let region = KvRowRegion::probe(&g, fixture_binding(&g, 16)).unwrap();
    let mut reader =
        store.compile_bound_rows(LAYOUT, region, InferenceSession::builder(), 4096, false)?;
    let raw = [0i64, 1].map(i64::to_le_bytes);
    let masks = raw
        .each_ref()
        .map(|n| [("valid", KvRowMask::ValidLength(n))]);
    let rows = [
        ("q", &[0.; 4][..]),
        ("q2", &[0.; 4]),
        ("k", &[1., 1.]),
        ("v", &[4., -4.]),
    ];
    let feeds = masks.each_ref().map(|m| KvRowInputs {
        rows: &rows,
        masks: m,
    });
    let (mut pending, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
    assert_eq!(&head.version()?, pin.version());
    let chunk = pending.pop().unwrap();
    let both = |x: f32| vec![x, -x, x, -x];
    assert_eq!(
        chunk.contexts(),
        &[vec![both(0.), both(2.5)], vec![both(1.), both(3.)]]
    );
    let next = chunk.publish_prefix(2.try_into()?)?;
    assert_eq!(next.get().rows(), 3);
    assert_eq!(pin.get().rows(), 1);
    Ok(())
}

#[test]
fn start_aligned_readers_project_only_the_visible_leading_keys() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=48 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let mut keep = [1; 48];
    keep[1] = 0;
    let mut bias = [0.; 48];
    bias[1] = f32::NEG_INFINITY;
    let rows = [("q", &[0.; 8][..])];
    for dtype in [None, Some(DataType::Bool), Some(DataType::Float32)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [k, v] = ["k", "v"]
            .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 48, 2])));
        let [q, y] = ["q", "y"]
            .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 2, 2, 2])));
        g.set_inputs(vec![q, k, v]);
        let mask = dtype.map(|ty| {
            let id = g.create_named_value("mask", ty, static_shape([48]));
            g.add_input(id);
            id
        });
        let mut read = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), mask],
            vec![y],
        );
        if mask.is_none() {
            read.attributes
                .insert("is_causal".into(), Attribute::Int(1));
        } else {
            read.attributes
                .insert("left_window_size".into(), Attribute::Int(0));
            read.attributes
                .insert("right_window_size".into(), Attribute::Int(1));
        }
        g.insert_node(read);
        g.add_output(y);
        let binding = nxrt_ir::state::KvBinding {
            past: [k, v],
            present: None,
            capacity: 48.try_into()?,
        };
        let graph =
            nxrt_ir::state::RecognizedKvGraph::new(g, &[binding]).map_err(anyhow::Error::msg)?;
        let region = graph.partition_kv_rows().unwrap().regions.pop().unwrap().0;
        let layout = ReplicaLayout {
            batch: 1,
            queries: 2,
            blocks: 3,
            blocks_per_sequence: 3,
        };
        // Exactly one 16-key page, table, Q, Y and the original mask row.
        // No spare bytes for a query endpoint or a length binding.
        let mask_bytes = match dtype {
            None => 0,
            Some(DataType::Bool) => 16,
            _ => 64,
        };
        let mut reader = store.compile_bound_rows(
            layout,
            region,
            InferenceSession::builder(),
            256 + 4 + 32 + 32 + mask_bytes,
            false,
        )?;
        assert!(reader.graph().nodes().values().all(|n| !matches!(
            n.op_type.as_str(),
            "Range" | "Less" | "GreaterOrEqual" | "And" | "Where"
        )));
        let masks = match dtype {
            None => vec![],
            Some(DataType::Bool) => vec![("mask", KvRowMask::padding(&keep))],
            _ => vec![("mask", KvRowMask::Additive([1, 1, 1, 48], &bias))],
        };
        let (result, writes) = reader.read(&[(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )])?;
        let second = if mask.is_none() { 1.5 } else { 3. };
        assert_eq!(result.contexts[0][0], [1., -1., second, -second].repeat(2));
        assert_eq!(writes.pages, 1);
        assert_eq!(writes.kv_bytes, if mask.is_none() { 32 } else { 48 });
        assert_eq!(pin.get().rows(), 48);
    }
    Ok(())
}

#[test]
fn single_step_past_reader_projects_only_the_new_page() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=16 {
        append(&cpu, &head, i as f32)?;
    }
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let [past, step, next] =
        ["past", "step", "next"].map(|s| nxrt_ir::Dim::Symbolic(g.intern_symbol(s)));
    let mut pair = |names: [&str; 2], length| {
        let mut shape = static_shape([1, 1, 1, 2]);
        shape[2] = length;
        names.map(|name| g.create_named_value(name, DataType::Float32, shape.clone()))
    };
    let [pk, pv] = pair(["pk", "pv"], past);
    let [k, v] = pair(["k", "v"], step);
    let [nk, nv] = pair(["nk", "nv"], next);
    let [q, y] = pair(["q", "y"], 1.into());
    g.set_inputs(vec![pk, pv, q, k, v]);
    let mut read = Node::new(
        NodeId(0),
        "Attention",
        vec![Some(q), Some(k), Some(v), None, Some(pk), Some(pv)],
        vec![y, nk, nv],
    );
    for name in ["left_window_size", "right_window_size"] {
        read.attributes.insert(name.into(), Attribute::Int(0));
    }
    g.insert_node(read);
    g.set_outputs(vec![y, nk, nv]);
    let binding = nxrt_ir::state::KvBinding {
        past: [pk, pv],
        present: Some([nk, nv]),
        capacity: 48.try_into()?,
    };
    let region = KvRowRegion::probe(&g, binding).unwrap();
    assert_eq!(
        region.reader_options().next().unwrap().alignment,
        nxrt_ir::state::KvAlignment::AfterPast
    );
    let layout = ReplicaLayout {
        batch: 1,
        queries: 1,
        blocks: 3,
        blocks_per_sequence: 3,
    };
    let mut reader = store.compile_bound_rows(
        layout,
        region,
        InferenceSession::builder(),
        256 + 4 + 8 + 8 + 8,
        false,
    )?;
    let rows = [("q", &[0., 0.][..]), ("k", &[0., 0.]), ("v", &[17., -17.])];
    let (pending, writes) = reader.stage(vec![(reserve(&head), KvRowInputs::unmasked(&rows))])?;
    assert_eq!((writes.pages, writes.kv_bytes), (1, 16));
    assert_eq!(pending[0].contexts()[0], [17., -17.]);
    assert_eq!(head.pin()?.get().rows(), 16);
    drop(pending);
    assert_eq!(head.pin()?.get().rows(), 16);
    Ok(())
}

#[test]
fn ragged_start_windows_share_one_padding_limit_per_lane() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let short = append(&cpu, &head, 1.)?;
    for x in 2..=4 {
        append(&cpu, &head, x as f32)?;
    }
    let long = head.pin()?;
    for dtype in [None, Some(DataType::Float32), Some(DataType::Bool)] {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let mut shape = static_shape([1, 1, 1, 2]);
        shape[2] = nxrt_ir::Dim::Symbolic(g.intern_symbol("keys"));
        let [k, v] =
            ["k", "v"].map(|name| g.create_named_value(name, DataType::Float32, shape.clone()));
        let dims = static_shape([1, 2, 3, 2]);
        let q = g.create_named_value("q", DataType::Float32, dims.clone());
        g.set_inputs(vec![q, k, v]);
        let mask = dtype.map(|ty| {
            let id = g.create_named_value("gate", ty, static_shape([]));
            g.add_input(id);
            id
        });
        for causal in [true, false] {
            let y = g.create_named_value(
                if causal { "causal" } else { "local" },
                DataType::Float32,
                dims.clone(),
            );
            let mut read = Node::new(
                NodeId(0),
                "Attention",
                vec![Some(q), Some(k), Some(v), mask],
                vec![y],
            );
            if causal {
                read.attributes
                    .insert("is_causal".into(), Attribute::Int(1));
            } else {
                read.attributes
                    .insert("left_window_size".into(), Attribute::Int(0));
                read.attributes
                    .insert("right_window_size".into(), Attribute::Int(1));
            }
            g.insert_node(read);
            g.add_output(y);
        }
        let binding = nxrt_ir::state::KvBinding {
            past: [k, v],
            present: None,
            capacity: 48.try_into()?,
        };
        let graph =
            nxrt_ir::state::RecognizedKvGraph::new(g, &[binding]).map_err(anyhow::Error::msg)?;
        let region = graph.partition_kv_rows().unwrap().regions.pop().unwrap().0;
        assert_eq!(region.fixed_read_len(), None);
        let layout = ReplicaLayout {
            batch: 2,
            queries: 6,
            blocks: 6,
            blocks_per_sequence: 3,
        };
        // Two pages, two table entries, one shared Q, two Y and two INT32 limits.
        let (gate_bytes, masks) = match dtype {
            None => (0, vec![]),
            Some(DataType::Bool) => (2, vec![("gate", KvRowMask::Boolean([1; 4], &[1]))]),
            _ => (8, vec![("gate", KvRowMask::Additive([1; 4], &[1.5]))]),
        };
        let mut reader = store.compile_bound_rows(
            layout,
            region,
            InferenceSession::builder(),
            512 + 8 + 3 * 96 + 8 + gate_bytes,
            false,
        )?;
        assert_eq!(reader.runs_per_batch(), 1);
        let nodes = reader.graph().nodes();
        assert!(nodes.values().all(|n| n.op_type != "Expand"));
        if let Some(ty) = dtype {
            let combine = if ty == DataType::Bool { "And" } else { "Where" };
            assert_eq!(nodes.values().filter(|n| n.op_type == combine).count(), 1);
        }
        let rows = [("q", &[0.; 12][..])];
        let feeds = KvRowInputs {
            rows: &rows,
            masks: &masks,
        };
        let both = |values: [f32; 3]| {
            values
                .into_iter()
                .flat_map(|x| [x, -x])
                .collect::<Vec<_>>()
                .repeat(2)
        };
        for (run, short_lane) in [0, 1, 0].into_iter().enumerate() {
            let mut batch = [(short.get(), feeds), (long.get(), feeds)];
            batch.swap(0, short_lane);
            let (result, _) = reader.read(&batch)?;
            assert_eq!(
                result.contexts[short_lane],
                [both([1.; 3]), both([1., 0., 0.])]
            );
            assert_eq!(
                result.contexts[1 - short_lane],
                [both([1., 1.5, 2.]), both([1.5, 2.5, 3.5])]
            );
            let uploaded = reader
                .binding_transfers()
                .find(|(name, _)| *name == "prefix")
                .unwrap()
                .1
                .host_upload_bytes;
            assert_eq!(uploaded, 8 * (run as u64 + 1));
        }
        // A reused binding must still apply the gate lane by lane, even
        // when both readers reuse the same padded operand.
        let hidden = match dtype {
            None => continue,
            Some(DataType::Bool) => KvRowMask::Boolean([1; 4], &[0]),
            _ => KvRowMask::Additive([1; 4], &[f32::NEG_INFINITY]),
        };
        let closed = KvRowInputs {
            rows: &rows,
            masks: &[("gate", hidden)],
        };
        let (result, _) = reader.read(&[(short.get(), feeds), (long.get(), closed)])?;
        assert_eq!(result.contexts[0], [both([1.; 3]), both([1., 0., 0.])]);
        assert_eq!(result.contexts[1], [both([0.; 3]), both([0.; 3])]);
    }
    Ok(())
}

// Both readers use identical Q, scores and windows. Only the provenance of
// nonpad_kv_seqlen distinguishes a repeat from two independent computations.
fn prefixes(shared: bool) -> KvRowRegion {
    paired_readers(shared, |_, _| {})
}

fn paired_readers(shared: bool, customize: impl FnMut(&str, &mut Node)) -> KvRowRegion {
    paired_bank(48, shared, DataType::Bool, customize)
}

fn paired_bank(
    keys: usize,
    shared: bool,
    dtype: DataType,
    mut customize: impl FnMut(&str, &mut Node),
) -> KvRowRegion {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let mut input = |name, dtype, shape| {
        let id = g.create_named_value(name, dtype, shape);
        g.add_input(id);
        id
    };
    let [k, v] =
        ["k", "v"].map(|name| input(name, DataType::Float32, static_shape([1, 1, keys, 2])));
    let q = input("q", DataType::Float32, static_shape([1, 2, 2, 2]));
    let keep = input("keep", dtype, static_shape([keys]));
    let a = input("a", DataType::Int64, static_shape([1]));
    let b = if shared {
        a
    } else {
        input("b", DataType::Int64, static_shape([1]))
    };
    for (name, n) in [("first", a), ("second", b)] {
        let out = g.create_named_value(name, DataType::Float32, static_shape([1, 2, 2, 2]));
        let mut read = Node::new(
            NodeId(0),
            "Attention",
            vec![Some(q), Some(k), Some(v), Some(keep), None, None, Some(n)],
            vec![out],
        );
        read.attributes
            .insert("is_causal".into(), Attribute::Int(1));
        read.attributes
            .insert("left_window_size".into(), Attribute::Int(1));
        customize(name, &mut read);
        g.insert_node(read);
        g.add_output(out);
    }
    let graph = nxrt_ir::state::RecognizedKvGraph::new(
        g,
        &[nxrt_ir::state::KvBinding {
            past: [k, v],
            present: None,
            capacity: keys.try_into().unwrap(),
        }],
    )
    .unwrap();
    let mut partition = graph.partition_kv_rows().expect("bounded paired readers");
    assert_eq!(partition.regions.len(), 1);
    partition.regions.pop().unwrap().0
}

#[test]
fn visible_ranges_reject_ambiguous_or_invalid_rows() {
    let shape = [1, 1, 1, 8];
    for ranges in [&[2..5, 4..7], &[3..5, 0..1], &[0..2, 3..3], &[0..2, 4..9]] {
        let err = KvRangeMask::new(DataType::Bool, shape, &[ranges]).unwrap_err();
        assert!(err.contains("mask row 0"), "{err}");
    }
    assert!(KvRangeMask::new(DataType::Int32, shape, &[&[]]).is_err());
    assert!(KvRangeMask::new(DataType::Bool, shape, &[]).is_err());
    assert!(KvRangeMask::new(DataType::Bool, [1, usize::MAX, 2, 8], &[]).is_err());
    let rows: [&[std::ops::Range<usize>]; 2] = [&[], &[0..1, 1..8]];
    let mask = KvRangeMask::new(DataType::Bool, [1, 1, 2, 8], &rows).unwrap();
    assert_eq!(mask.row(7, 1), Some(rows[1]));
    assert_eq!(mask.row(0, 2), None);
}

#[test]
fn visible_ranges_intersect_windows_and_preserve_the_writer_on_error() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=18 {
        append(&cpu, &head, i as f32)?;
    }
    let base = head.pin()?;
    let plan = || {
        region_with(
            [None, Some(2)],
            [1.; 2],
            [None; 2],
            Scores::Explicit { shared_bias: true },
        )
    };
    let direct = store.bind(
        StateProgram::select(plan()?, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    let mut replica = boundary_reader(
        &store,
        None,
        ReplicaLayout {
            blocks: 2,
            blocks_per_sequence: 2,
            queries: 1,
            batch: 1,
        },
        plan()?,
        4096,
    )?;
    let rows = [("q", &[0.; 4][..]), ("k", &[19., 1.]), ("v", &[19., -19.])];
    let lists: [&[std::ops::Range<usize>]; 2] = [&[0..2, 17..19], &[]];
    let bias = [&[0..1, 15..18][..]];
    let visible =
        KvRangeMask::new(DataType::Bool, [1, 2, 1, 19], &lists).map_err(anyhow::Error::msg)?;
    let scores =
        KvRangeMask::new(DataType::Float32, [1, 1, 1, 19], &bias).map_err(anyhow::Error::msg)?;
    let masks = [
        ("keep", KvRowMask::Ranges(visible)),
        ("bias", KvRowMask::Ranges(scores)),
    ];
    let input = KvRowInputs {
        rows: &rows,
        masks: &masks,
    };
    let pages = store.live_page_counts()?;
    for bad in [
        KvRowMask::Ranges(scores),
        KvRowMask::Ranges(KvRangeMask::new(DataType::Bool, [1, 1, 1, 18], &bias).unwrap()),
        KvRowMask::Boolean([1, 1, 1, 19], &[2; 19]),
    ] {
        let invalid = [("keep", bad), masks[1]];
        let input = KvRowInputs {
            rows: &rows,
            masks: &invalid,
        };
        let error = direct.stage(reserve(&head), input).err().unwrap();
        assert!(format!("{error:#}").contains("keep"), "{error:#}");
        assert!(replica.stage(vec![(reserve(&head), input)]).is_err());
        assert_eq!(store.live_page_counts()?, pages);
        assert_eq!(&head.version()?, base.version());
    }
    let (mut pending, _) = replica.stage(vec![(reserve(&head), input)])?;
    let actual = pending.pop().unwrap().contexts().to_vec();
    let outcome = direct.stage(reserve(&head), input)?.publish()?;
    assert_eq!(outcome.contexts, actual);
    assert_eq!(actual[0], [10., -10., 0., 0.]);
    assert_eq!(actual[1], [17.5, -17.5, 17.5, -17.5]);
    // Four keys on the first head, then two per head after clipping.
    assert_eq!(outcome.bytes_read, (4 + 2 * 2) * 16);
    assert_eq!(base.get().rows(), 18);
    assert_eq!(outcome.state.get().rows(), 19);
    Ok(())
}

#[test]
fn compact_windows_check_both_origins_of_a_shared_bias() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=64 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let plan = || {
        paired_bank(64, true, DataType::Float32, |name, read| {
            if name == "first" {
                // Two leading queries with a one-key left window.
                read.set_inputs(read.inputs()[..4].to_vec());
            } else {
                // Causal tail queries aligned to a dynamic nonpad length.
                read.attributes.remove("left_window_size");
            }
        })
    };
    let layout = |pages| ReplicaLayout {
        blocks: pages,
        blocks_per_sequence: pages,
        batch: 1,
        queries: 2,
    };
    let mut narrow = boundary_reader(&store, None, layout(2), plan(), 4096)?;
    let mut full = boundary_reader(&store, None, layout(4), plan(), 4096)?;
    let rows = [("q", &[0.; 8][..])];
    let mut bias = [f32::NEG_INFINITY; 64];
    bias[..2].fill(0.);
    bias[62..].fill(0.);
    let runs: [&[std::ops::Range<usize>]; 1] = [&[0..2, 62..64]];
    let ranges =
        KvRangeMask::new(DataType::Float32, [1, 1, 1, 64], &runs).map_err(anyhow::Error::msg)?;
    for n in [64i64, 63, 1, 0, 64] {
        let length = n.to_le_bytes();
        let masks = [
            ("keep", KvRowMask::Additive([1, 1, 1, 64], &bias)),
            ("a", KvRowMask::ValidLength(&length)),
        ];
        let batch = [(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )];
        let expected = full.read(&batch)?.0;
        assert_eq!(expected.contexts[0][0], [1., -1., 1.5, -1.5].repeat(2));
        if n == 64 {
            assert_eq!(expected.contexts[0][1], [22., -22., 32.5, -32.5].repeat(2));
        }
        assert_eq!(narrow.read(&batch)?.0, expected);
        let sparse = [("keep", KvRowMask::Ranges(ranges)), masks[1]];
        let (out, writes) = narrow.read(&[(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &sparse,
            },
        )])?;
        assert_eq!(out, expected);
        assert_eq!(writes.kv_bytes, 0);
    }
    // Removing the first page would move key 48 to column zero, exposing
    // it to a query that can only see logical key zero.
    bias[..2].fill(f32::NEG_INFINITY);
    bias[48] = 0.;
    let masks = [
        ("keep", KvRowMask::Additive([1, 1, 1, 64], &bias)),
        ("a", KvRowMask::ValidLength(&64i64.to_le_bytes())),
    ];
    let batch = [(
        pin.get(),
        KvRowInputs {
            rows: &rows,
            masks: &masks,
        },
    )];
    let err = narrow.read(&batch).unwrap_err();
    assert!(
        format!("{err:#}").contains("shifts reader 0 query 0"),
        "{err:#}"
    );
    assert_eq!(full.read(&batch)?.0.contexts[0][0], [0.; 8]);
    Ok(())
}

#[test]
fn compact_shared_bias_uses_the_longest_live_prefix() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=48 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let layout = ReplicaLayout {
        blocks: 2,
        blocks_per_sequence: 2,
        queries: 2,
        batch: 1,
    };
    let region = paired_bank(48, false, DataType::Float32, |_, read| {
        read.attributes.clear()
    });
    let mut reader = boundary_reader(&store, None, layout, region, 4096)?;
    let mut bias = [f32::NEG_INFINITY; 48];
    bias[1] = 0.;
    bias[32] = 0.;
    let runs: [&[std::ops::Range<usize>]; 1] = [&[1..2, 32..33]];
    let shared =
        KvRangeMask::new(DataType::Float32, [1, 1, 1, 48], &runs).map_err(anyhow::Error::msg)?;
    let rows = [("q", &[0.; 8][..])];
    for (a, b, first, second) in [
        (33i64, 2i64, 17.5, 2.),
        (0, 48, 0., 17.5),
        (32, 48, 2., 17.5),
    ] {
        let masks = [
            ("keep", KvRowMask::Additive([1, 1, 1, 48], &bias)),
            ("a", KvRowMask::ValidLength(&a.to_le_bytes())),
            ("b", KvRowMask::ValidLength(&b.to_le_bytes())),
        ];
        let (out, _) = reader.read(&[(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )])?;
        assert_eq!(out.contexts[0][0], [first, -first].repeat(4));
        assert_eq!(out.contexts[0][1], [second, -second].repeat(4));
        let sparse = [("keep", KvRowMask::Ranges(shared)), masks[1], masks[2]];
        let (again, writes) = reader.read(&[(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &sparse,
            },
        )])?;
        assert_eq!(again, out);
        assert_eq!(writes, ReplicaWrites::default());
    }
    Ok(())
}

#[test]
fn compact_pages_cover_all_masks_heads_and_queries() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=49 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let plan = || -> anyhow::Result<_> {
        let mut g = Graph::new();
        g.set_opset_import("", 29);
        let [k, v] = ["k", "v"]
            .map(|name| g.create_named_value(name, DataType::Float32, static_shape([1, 1, 49, 2])));
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 2, 2]));
        g.set_inputs(vec![k, v, q]);
        for (name, dtype) in [("keep", DataType::Bool), ("bias", DataType::Float32)] {
            let mask = g.create_named_value(name, dtype, static_shape([1, 2, 2, 49]));
            g.add_input(mask);
            let out = g.create_named_value(
                format!("{name}_out"),
                DataType::Float32,
                static_shape([1, 2, 2, 2]),
            );
            g.insert_node(Node::new(
                NodeId(0),
                "Attention",
                vec![Some(q), Some(k), Some(v), Some(mask)],
                vec![out],
            ));
            g.add_output(out);
        }
        let graph = nxrt_ir::state::RecognizedKvGraph::new(
            g,
            &[nxrt_ir::state::KvBinding {
                past: [k, v],
                present: None,
                capacity: 49.try_into()?,
            }],
        )
        .map_err(anyhow::Error::msg)?;
        let mut regions = graph.partition_kv_rows().unwrap().regions;
        assert_eq!(regions.len(), 1);
        Ok(regions.pop().unwrap().0)
    };
    let layout = |pages| ReplicaLayout {
        blocks: pages,
        blocks_per_sequence: pages,
        batch: 1,
        queries: 2,
    };
    let mut reference = boundary_reader(&store, None, layout(4), plan()?, 8192)?;
    let mut narrow = boundary_reader(&store, None, layout(2), plan()?, 8192)?;
    let rows = [("q", &[0.; 8][..])];
    let mut keep = [0; 4 * 49];
    let mut bias = [f32::NEG_INFINITY; 4 * 49];
    // The final Boolean row alone needs the tail. Only the additive reader
    // needs the first page. The other rows must stay fully masked.
    keep[3 * 49 + 48] = 1;
    bias[49] = -10000.;
    bias[2 * 49 + 15] = 0.;
    let shape = [1, 2, 2, 49];
    for pass in 0..3 {
        if pass == 1 {
            bias[2 * 49 + 48] = 3f32.ln();
        } else if pass == 2 {
            bias.fill(f32::NEG_INFINITY);
            keep.fill(0);
        }
        let masks = [
            ("keep", KvRowMask::Boolean(shape, &keep)),
            ("bias", KvRowMask::Additive(shape, &bias)),
        ];
        let batch = [(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )];
        let (out, writes) = narrow.read(&batch)?;
        let expected = reference.read(&batch)?.0.contexts;
        if pass == 0 {
            let tail = 48..49;
            let visible: [&[std::ops::Range<usize>]; 4] =
                [&[], &[], &[], std::slice::from_ref(&tail)];
            let keep =
                KvRangeMask::new(DataType::Bool, shape, &visible).map_err(anyhow::Error::msg)?;
            let mixed = [("keep", KvRowMask::Ranges(keep)), masks[1]];
            let (again, diff) = narrow.read(&[(
                pin.get(),
                KvRowInputs {
                    rows: &rows,
                    masks: &mixed,
                },
            )])?;
            assert_eq!(out, again);
            assert_eq!(diff, ReplicaWrites::default());
        }
        for (context, full) in out.contexts[0].iter().zip(&expected[0]) {
            assert_eq!(context.len(), full.len());
            for (&a, &b) in context.iter().zip(full) {
                assert!((a - b).abs() < 1e-5, "projected {a}, full {b}");
            }
        }
        if pass == 0 {
            assert_eq!(writes.kv_bytes, 17 * 16);
            assert_eq!(out.contexts[0][0], [0., 0., 0., 0., 0., 0., 49., -49.]);
            assert_eq!(out.contexts[0][1], [0., 0., 1., -1., 16., -16., 0., 0.]);
            for live in [f32::MIN, f32::INFINITY, f32::NAN] {
                let mut extra = bias;
                extra[16] = live;
                let over = [masks[0], ("bias", KvRowMask::Additive(shape, &extra))];
                let err = narrow
                    .read(&[(
                        pin.get(),
                        KvRowInputs {
                            rows: &rows,
                            masks: &over,
                        },
                    )])
                    .unwrap_err();
                assert!(err.to_string().contains("blocks_per_sequence"), "{err:#}");
            }
            assert_eq!(narrow.read(&batch)?.1, ReplicaWrites::default());
        } else if pass == 1 {
            assert!((out.contexts[0][1][4] - 40.75).abs() < 1e-5);
            assert_eq!(writes.kv_bytes, 0);
        } else {
            assert!(out.contexts[0].iter().flatten().all(|&x| x == 0.));
        }
    }
    Ok(())
}

#[test]
fn mixed_origins_preserve_independent_windows_over_the_same_query_and_mask() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=48 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let region = paired_readers(true, |name, read| {
        if name == "first" {
            read.set_inputs(read.inputs()[..4].to_vec());
        }
    });
    let layout = ReplicaLayout {
        batch: 1,
        queries: 2,
        blocks: 3,
        blocks_per_sequence: 3,
    };
    // Both origins borrow the same raw padding edge, with one length
    // for the tail and no per-query endpoints for the leading reader.
    let mut reader = store.compile_bound_rows(
        layout,
        region,
        InferenceSession::builder(),
        768 + 12 + 32 + 64 + 48 + 8,
        false,
    )?;
    let mut keep = [1; 48];
    keep[0] = 0;
    let rows = [("q", &[0.; 8][..])];
    // Only the second reader follows the changing frontier, including a
    // negative first query. It can require pages distant from the first.
    for (n, a, b) in [(48_i64, 46.5, 47.5), (1, 0., 0.), (17, 15.5, 16.5)] {
        let length = n.to_le_bytes();
        let masks = [
            ("keep", KvRowMask::padding(&keep)),
            ("a", KvRowMask::ValidLength(&length)),
        ];
        let (result, _) = reader.read(&[(
            pin.get(),
            KvRowInputs {
                rows: &rows,
                masks: &masks,
            },
        )])?;
        assert_eq!(result.contexts[0][0], [0., 0., 2., -2.].repeat(2));
        assert_eq!(result.contexts[0][1], [a, -a, b, -b].repeat(2));
    }
    Ok(())
}

#[test]
fn independent_prefixes_rebase_shared_pages_masks_and_serial_inputs() -> anyhow::Result<()> {
    check_prefixes(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_independent_prefixes_rebase_shared_pages_masks_and_serial_inputs() -> anyhow::Result<()> {
    check_prefixes(Some(metal()?))
}

#[test]
fn packed_chunks_and_ramps_use_absolute_keys() -> anyhow::Result<()> {
    check_score_windows(None, false)?;
    check_score_windows(None, true)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_packed_chunks_and_ramps_use_absolute_keys() -> anyhow::Result<()> {
    check_score_windows(Some(metal()?), false)
}

#[test]
#[ignore = "requires Drift Metal whole-partition compilation for the score reduction"]
fn metal_reduced_logit_preserves_the_original_column() -> anyhow::Result<()> {
    check_score_windows(Some(metal()?), true)
}

fn score_window_region(size: usize, reduce: bool) -> anyhow::Result<KvRowRegion> {
    use nxrt_ir::state::{KvScoreMode, NativeStateGraph};
    use nxrt_mobius::{
        builder::Input,
        nn::{ChunkedAttentionMask, LinearDistanceBias},
    };

    let mut g = GraphBuilder::new(Limits {
        max_nodes: 64,
        max_inline_bytes: 512,
    });
    let past = g.kv_state_input("history")?;
    let mut row = |name, h: usize| {
        g.input(
            name,
            DataType::Float32,
            vec![1.into(), h.into(), 1.into(), 2.into()],
        )
    };
    let q = row("q", 2)?;
    let k = row("k", 1)?;
    let v = row("v", 1)?;
    let next = past.append(&mut g.ops(), &k, &v)?;
    let opts = KvAttentionOptions {
        visibility: KvVisibility {
            causal: true,
            left: Some(0),
            right: None,
        },
        ..Default::default()
    };
    let chunk =
        ChunkedAttentionMask::new(size)?.same_chunk_for_history(&mut g.ops(), &q, &next, None)?;
    let bias = LinearDistanceBias::new(vec![0.125, -0.25])?.for_history(&mut g.ops(), &next)?;
    let a = next.attention_with_options(&mut g.ops(), &q, opts, Some(&chunk))?;
    g.output("first", &a)?;
    let z = if reduce {
        let [b, scores] =
            next.attention_with_scores(&mut g.ops(), &q, opts, Some(&bias), KvScoreMode::Masked)?;
        g.output("second", &b)?;
        Some(g.ops().onnx(
            "ReduceLogSumExp",
            &[(&scores).into(), Input::Ints(&[-1])],
            &[],
        )?)
    } else {
        let b = next.attention_with_options(&mut g.ops(), &q, opts, Some(&bias))?;
        g.output("second", &b)?;
        None
    };
    g.kv_state_output("next", &next)?;
    if let Some(z) = z {
        g.output("z", &z)?;
    }
    let graph = g.finish()?;
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 64.try_into()?,
    };
    with_reader_lengths(NativeStateGraph::new(graph, &[input]).map_err(anyhow::Error::msg)?)
}

fn check_score_windows(
    plugin: Option<Arc<PluginExecutionProvider>>,
    reduce: bool,
) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=34 {
        append(&cpu, &head, i as f32)?;
    }
    for size in [15, 64] {
        let region = score_window_region(size, reduce)?;
        let layout = ReplicaLayout {
            batch: 1,
            queries: 1,
            blocks: 3,
            blocks_per_sequence: 3,
        };
        let placement = match &plugin {
            Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
            None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        };
        // Two KV pages and IDs, lengths, shared Q, contexts, bounds,
        // a two-head ramp over 32 columns and optional log normalizers.
        let limit = 512 + 8 + 16 + 16 + 32 + 8 + 256 + 8 * usize::from(reduce);
        let mut reader = store.compile_bound_rows(layout, region, placement, limit, false)?;
        assert_eq!(reader.runs_per_batch(), 1);
        if plugin.is_some() {
            assert!(reader.graph().nodes().values().all(is_plugin_fused_node));
        }
        let rows = [("q", &[0.; 4][..]), ("k", &[35., 1.]), ("v", &[35., -35.])];
        for [a, b] in [
            [35i64, 1],
            [1, 35],
            [30, 1],
            [31, 35],
            [33, 1],
            [0, 35],
            [35, 2],
        ] {
            let masks = [
                ("a", KvRowMask::ValidLength(&a.to_le_bytes())),
                ("b", KvRowMask::ValidLength(&b.to_le_bytes())),
            ];
            let (pending, _) = reader.stage_chunks([(
                reserve(&head),
                [KvRowInputs {
                    rows: &rows,
                    masks: &masks,
                }],
            )])?;
            let chunk = &pending[0];
            let first = if a as usize > 34 / size * size {
                a as f32
            } else {
                0.
            };
            assert_eq!(chunk.contexts()[0].len(), 2);
            for (actual, x) in chunk.contexts()[0].iter().zip([first, b as f32]) {
                assert_eq!(actual, &[x, -x, x, -x]);
            }
            // Softmax hides a uniform shift. The sole visible logit
            // reveals whether the ramp still uses the source column.
            let key = (b - 1) as f32;
            assert_eq!(
                chunk.log_normalizer(0, 1),
                reduce.then_some(&[key * 0.125, key * (-0.25)][..])
            );
        }
    }
    Ok(())
}

fn chunk_prefixes(
    plugin: Option<&Arc<PluginExecutionProvider>>,
    size: usize,
    global: bool,
    pages: usize,
) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=34 {
        append(&cpu, &head, i as f32)?;
    }
    let graph = build_graph(
        [None; 2],
        [1.; 2],
        [None; 2],
        Scores::Chunks {
            size,
            global,
            holes: false,
        },
    )?;
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: 64.try_into()?,
    };
    let region = with_reader_lengths(
        nxrt_ir::state::NativeStateGraph::new(graph, &[input]).map_err(anyhow::Error::msg)?,
    )?;
    let layout = ReplicaLayout {
        queries: 1,
        batch: 1,
        blocks: 3,
        blocks_per_sequence: 3,
    };
    let placement = match plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    // KV pool, block table, lengths, Q, two outputs and optional mask.
    let columns = pages * 16;
    let mask_bytes = if size == 16 && !global { 0 } else { 8 };
    let limit = columns * 16 + pages * 4 + 16 + 16 + 32 + mask_bytes;
    let mut reader = store.compile_bound_rows(layout, region, placement, limit, false)?;
    let rows = [("q", &[0.; 4][..]), ("k", &[35., 1.]), ("v", &[35., -35.])];
    let cases = [[17i64, 31], [1, 35], [32, 33], [34, 35], [35, 0], [16, 1]];
    for (case, ends) in cases.into_iter().enumerate() {
        let raw = ends.map(i64::to_le_bytes);
        let masks = [
            ("a", KvRowMask::ValidLength(&raw[0])),
            ("b", KvRowMask::ValidLength(&raw[1])),
        ];
        let (pending, writes) = reader.stage_chunks([(
            reserve(&head),
            [KvRowInputs {
                rows: &rows,
                masks: &masks,
            }],
        )])?;
        // The physical end 35 determines membership. Uniform logits
        // give the mean of the remaining values after prefix clipping.
        let start = (34 / size * size) as i64;
        let mut empty = true;
        assert_eq!(pending[0].contexts()[0].len(), 2);
        for (i, (actual, end)) in pending[0].contexts()[0].iter().zip(ends).enumerate() {
            assert_eq!(actual.len(), 4);
            let lo = if global && i == 1 { 0 } else { start };
            let x = if end <= lo {
                0.
            } else {
                empty = false;
                (lo + 1 + end) as f32 / 2.
            };
            assert!(
                actual
                    .iter()
                    .zip([x, -x, x, -x])
                    .all(|(got, want)| (got - want).abs() < 1e-5),
                "chunk {size}, global {global}, ends {ends:?}, got {actual:?}, expected ±{x}"
            );
        }
        if empty {
            assert_eq!((writes.pages, writes.kv_bytes), (0, 0));
        }
        if case + 1 == cases.len() {
            // Empty reads must not truncate the append.
            let live = pending
                .into_iter()
                .next()
                .unwrap()
                .publish_prefix(1.try_into()?)?;
            assert_eq!(live.get().rows(), 35);
        }
    }
    let uploaded: u64 = reader
        .binding_transfers()
        .filter(|(name, _)| name.starts_with("bounds") || name.starts_with("mask"))
        .map(|(_, stats)| stats.host_upload_bytes)
        .sum();
    assert_eq!(uploaded, (cases.len() * mask_bytes) as u64);
    Ok(())
}

fn check_prefixes(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    for (size, global, pages) in [(16, false, 1), (8, false, 1), (15, false, 2), (16, true, 3)] {
        chunk_prefixes(plugin.as_ref(), size, global, pages)?;
    }
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=48 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let layout = ReplicaLayout {
        batch: 1,
        queries: 2,
        blocks: 3,
        blocks_per_sequence: 3,
    };
    let rows = [("q", &[0.; 8][..])];
    let mut keep = [1; 48];
    keep[33] = 0;
    // One program fits 768 bytes of pages, 12 of table, Q and context,
    // one broadcast key mask and one INT64. A joint run adds 40 bytes.
    for (budget, shared) in [
        (None, false),
        (Some(900), false),
        (Some(940), false),
        (Some(900), true),
    ] {
        let region = prefixes(shared);
        let builder = match &plugin {
            Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
            None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        };
        let mut reader = if let Some(limit) = budget {
            store.compile_bound_rows(layout, region, builder, limit, false)?
        } else {
            store
                .host_replica(layout, &HostTensorAllocator::standalone())?
                .compile_rows(region, builder)?
        };
        let serial = budget == Some(900) && !shared;
        assert_eq!(reader.runs_per_batch(), if serial { 2 } else { 1 });
        let mut transferred = 0;
        let cases = [
            [0i64, 0],
            [0, 35],
            [2, 47],
            [47, 2],
            [35, 35],
            [36, 36],
            [38, 38],
            [37, 37],
            [34, 34],
            [17, 18],
            [1, 0],
        ];
        for [a, b] in cases {
            let b = if shared { a } else { b };
            let raw = [a, b].map(i64::to_le_bytes);
            let masks = [
                ("keep", KvRowMask::padding(&keep)),
                ("a", KvRowMask::ValidLength(&raw[0])),
                ("b", KvRowMask::ValidLength(&raw[1])),
            ];
            let feeds = KvRowInputs {
                rows: &rows,
                masks: &masks[..if shared { 2 } else { 3 }],
            };
            let (batch_outputs, writes) = reader.read(&[(pin.get(), feeds)])?;
            let out = batch_outputs.contexts;
            if a == 0 && b == 0 {
                assert_eq!((writes.pages, writes.kv_bytes), (0, 0));
            }
            if a == 0 && b == 35 {
                assert_eq!((writes.pages, writes.kv_bytes), (1, 3 * 4 * 4));
            }
            if [a, b] == [2, 47] {
                // Page 2 retains its first three rows. Page 0 enters in full.
                // Neither reader sees the intervening 16 rows of page 1.
                assert_eq!((writes.pages, writes.kv_bytes), (2, (16 + 12) * 16));
            }
            // 35 → 36 exposes one row and 38 → 37 clears one.
            if a == 36 {
                assert_eq!((writes.kv_bytes, writes.cleared_bytes), (16, 0));
            }
            if a == 37 {
                assert_eq!((writes.kv_bytes, writes.cleared_bytes), (0, 16));
            }
            // 37 → 34 also brings key 31 back into the window, so
            // refresh its block while trimming three rows from the last.
            if a == 34 {
                assert_eq!((writes.kv_bytes, writes.cleared_bytes), (16 * 16, 3 * 16));
            }
            if budget.is_some() {
                let bytes = reader
                    .binding_transfers()
                    .filter(|(name, _)| matches!(*name, "keys" | "values"))
                    .map(|(_, stats)| stats.host_upload_bytes)
                    .sum::<u64>();
                assert_eq!(
                    bytes - transferred,
                    (writes.kv_bytes + writes.cleared_bytes) as u64
                );
                transferred = bytes;
            }
            assert_eq!(out[0].len(), 2);
            for (values, n) in out[0].iter().zip([a, b]) {
                let mut expected = Vec::new();
                for end in [n - 1, n] {
                    let live = ((end - 2).max(0)..end)
                        .filter(|&i| keep[i as usize] == 1)
                        .map(|i| (i + 1) as f32)
                        .collect::<Vec<_>>();
                    let x = live.iter().sum::<f32>() / live.len().max(1) as f32;
                    expected.extend([x, -x]);
                }
                assert_eq!(
                    values,
                    &expected.repeat(2),
                    "lengths {a}/{b}, budget {budget:?}"
                );
            }
        }
        if budget.is_some() {
            let stats = reader
                .binding_transfers()
                .collect::<std::collections::HashMap<_, _>>();
            // All rebindings, including equal values, keep both
            // controls live unless they have the same graph source.
            let count = cases.len() as u64;
            let uploads = stats
                .iter()
                .filter(|(name, _)| name.starts_with("lengths"))
                .map(|(_, stats)| stats.host_upload_bytes)
                .sum::<u64>();
            assert_eq!(uploads, count * 8 * if shared { 1 } else { 2 });
            // Initial fill followed by the first-to-last changed byte
            // of each projected prefix, including the hole at key 33.
            let spans = if shared {
                [32, 0, 2, 14, 12, 1, 2, 1, 16, 0, 16]
            } else {
                // The two distant frontiers drop the middle page.
                [48, 3, 30, 0, 30, 1, 2, 1, 16, 1, 17]
            };
            assert_eq!(stats["mask"].host_upload_bytes, spans.iter().sum::<u64>());
            assert_eq!(
                stats["mask"].host_upload_calls,
                spans.iter().filter(|&&n| n > 0).count() as u64
            );
            assert_eq!(stats.contains_key("lengths1"), !serial && !shared);
            assert!(!stats.contains_key("mask1"));
            assert!(!stats.contains_key("q1"));
        }
    }
    Ok(())
}

#[test]
fn an_interior_page_can_enter_and_leave_through_another_lane() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=48 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let layout = ReplicaLayout {
        batch: 2,
        queries: 4,
        blocks: 3,
        blocks_per_sequence: 3,
    };
    let mut reader = store.compile_bound_rows(
        layout,
        prefixes(false),
        InferenceSession::builder(),
        4096,
        false,
    )?;
    let mut run = |ends: [[i64; 2]; 2]| -> anyhow::Result<_> {
        let words = ends.map(|pair| pair.map(i64::to_le_bytes));
        let masks = words.each_ref().map(|[a, b]| {
            [
                ("keep", KvRowMask::padding(&[1; 48])),
                ("a", KvRowMask::ValidLength(a)),
                ("b", KvRowMask::ValidLength(b)),
            ]
        });
        let inputs = masks.each_ref().map(|m| {
            (
                pin.get(),
                KvRowInputs {
                    rows: &[("q", &[0.; 8])],
                    masks: m,
                },
            )
        });
        let (out, writes) = reader.read(&inputs)?;
        for (contexts, lengths) in out.contexts.iter().zip(ends) {
            for (context, end) in contexts.iter().zip(lengths) {
                let (x, y) = if end == 0 {
                    (0., 0.)
                } else {
                    (end as f32 - 1.5, end as f32 - 0.5)
                };
                assert_eq!(context, &[x, -x, y, -y].repeat(2));
            }
        }
        Ok(writes)
    };
    let distant = [3, 48];
    let middle = [19, 32];
    assert_eq!(run([distant, [0, 0]])?.pages, 2);
    assert_eq!(run([distant, middle])?.kv_bytes, 256);
    assert_eq!(run([middle, distant])?.kv_bytes, 0);
    assert_eq!(run([distant, distant])?.cleared_bytes, 256);
    assert_eq!(run([middle, distant])?.kv_bytes, 256);
    assert_eq!(head.version()?, *pin.version());
    Ok(())
}

#[test]
fn compact_append_keeps_the_write_cut_and_reuses_only_the_parent_tail() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=34 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let g = build_graph([Some(0); 2], [1.; 2], [None; 2], Scores::Plain)?;
    let input = NativeKvInput {
        input: g.inputs()[0],
        capacity: 64.try_into()?,
    };
    let region = with_reader_lengths(
        nxrt_ir::state::NativeStateGraph::new(g, &[input]).map_err(anyhow::Error::msg)?,
    )?;
    let layout = ReplicaLayout {
        batch: 1,
        queries: 1,
        blocks: 2,
        blocks_per_sequence: 2,
    };
    let mut reader =
        store.compile_bound_rows(layout, region, InferenceSession::builder(), 4096, false)?;
    for value in [35., 71.] {
        let masks = [
            ("a", KvRowMask::ValidLength(&1i64.to_le_bytes())),
            ("b", KvRowMask::ValidLength(&35i64.to_le_bytes())),
        ];
        let rows = [
            ("q", &[0.; 4][..]),
            ("k", &[value, 1.]),
            ("v", &[value, -value]),
        ];
        let (mut pending, writes) = reader.stage_chunks([(
            reserve(&head),
            [KvRowInputs {
                rows: &rows,
                masks: &masks,
            }],
        )])?;
        let step = pending.pop().unwrap();
        assert_eq!(
            step.contexts()[0],
            [[1., -1.].repeat(2), [value, -value].repeat(2)]
        );
        assert_eq!(head.version()?, *pin.version());
        if value == 35. {
            assert_eq!(writes.kv_bytes, (16 + 3) * 16);
            drop(step);
        } else {
            assert_eq!(writes.kv_bytes, 16);
            let accepted = step.publish_prefix(1.try_into()?)?;
            assert_eq!(accepted.get().rows(), 35);
            let exported = accepted.get().export()?;
            assert_eq!(exported.layers[0].value[32], 17.);
            assert_eq!(exported.layers[0].value[68], 71.);
        }
    }
    assert_eq!(pin.get().rows(), 34);
    Ok(())
}

#[test]
fn two_columns_preserve_absolute_bias_across_a_gap_and_an_overflow() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=48 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let layout = ReplicaLayout {
        batch: 1,
        queries: 2,
        blocks: 2,
        blocks_per_sequence: 2,
    };
    let mut bias = [0.; 48];
    bias[0] = f32::NEG_INFINITY;
    bias[46] = f32::NEG_INFINITY;
    for bound in [false, true] {
        let region = paired_bank(48, false, DataType::Float32, |_, _| {});
        let builder = InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu);
        let mut reader = if bound {
            store.compile_bound_rows(layout, region, builder, 4096, false)?
        } else {
            store
                .host_replica(layout, &HostTensorAllocator::standalone())?
                .compile_rows(region, builder)?
        };
        let mut run = |a: i64, b: i64| {
            let masks = [
                ("keep", KvRowMask::Additive([1, 1, 1, 48], &bias)),
                ("a", KvRowMask::ValidLength(&a.to_le_bytes())),
                ("b", KvRowMask::ValidLength(&b.to_le_bytes())),
            ];
            reader.read(&[(
                pin.get(),
                KvRowInputs {
                    rows: &[("q", &[0.; 8])],
                    masks: &masks,
                },
            )])
        };
        let first = [2., -2., 2.5, -2.5].repeat(2);
        let last = [46., -46., 48., -48.].repeat(2);
        let (out, writes) = run(3, 48)?;
        assert_eq!(writes.pages, 2);
        assert_eq!(out.contexts[0], [first.clone(), last.clone()]);
        // The first window now straddles a boundary. A third page cannot fit.
        let err = run(18, 48).unwrap_err();
        assert!(
            format!("{err:#}").contains("blocks_per_sequence"),
            "{err:#}"
        );
        let (out, writes) = run(48, 3)?;
        assert_eq!(writes.kv_bytes, 0);
        assert_eq!(out.contexts[0], [last, first]);
    }
    assert_eq!(head.version()?, *pin.version());
    Ok(())
}

#[test]
fn distant_prefixes_exceeding_table_width_preserve_the_previous_binding() -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for i in 1..=48 {
        append(&cpu, &head, i as f32)?;
    }
    let pin = head.pin()?;
    let mut reader = store.compile_bound_rows(
        ReplicaLayout {
            blocks: 1,
            blocks_per_sequence: 1,
            batch: 1,
            queries: 2,
        },
        prefixes(false),
        InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
        4096,
        false,
    )?;
    let mut read = |n: i64| {
        let masks = [
            ("keep", KvRowMask::padding(&[1; 48])),
            ("a", KvRowMask::ValidLength(&n.to_le_bytes())),
            ("b", KvRowMask::ValidLength(&35i64.to_le_bytes())),
        ];
        reader.read(&[(
            pin.get(),
            KvRowInputs {
                rows: &[("q", &[0.; 8])],
                masks: &masks,
            },
        )])
    };
    let (first, writes) = read(36)?;
    assert_eq!(writes.pages, 1);
    let error = read(2).unwrap_err();
    assert!(
        format!("{error:#}").contains("blocks_per_sequence"),
        "{error:#}"
    );
    let (again, writes) = read(36)?;
    assert_eq!(again, first);
    assert_eq!(writes.kv_bytes, 0);
    assert_eq!(&head.version()?, pin.version());
    Ok(())
}

#[derive(Clone, Copy)]
enum Scores {
    Plain,
    Rows {
        dtype: DataType,
        distinct: bool,
    },
    Explicit {
        shared_bias: bool,
    },
    Chunks {
        size: usize,
        global: bool,
        holes: bool,
    },
}

fn build_graph(
    left: [Option<i64>; 2],
    scale: [f32; 2],
    caps: [Option<f32>; 2],
    scores: Scores,
) -> anyhow::Result<Graph> {
    let mut g = GraphBuilder::new(Limits {
        max_nodes: 40,
        max_inline_bytes: 512,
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
    let length = g.symbol("length")?;
    let mut operands = Vec::new();
    if let Scores::Rows { dtype, distinct } = scores {
        for name in ["a", "b"].into_iter().take(1 + usize::from(distinct)) {
            operands.push(g.input(name, dtype, vec![length])?);
        }
    }
    let chunk = if let Scores::Chunks { size, holes, .. } = scores {
        let keep = if holes {
            Some(g.input(
                "keep",
                DataType::Bool,
                vec![1.into(), 2.into(), 1.into(), length],
            )?)
        } else {
            None
        };
        Some(
            nxrt_mobius::nn::ChunkedAttentionMask::new(size)?.same_chunk_for_history(
                &mut g.ops(),
                &q,
                &next,
                keep.as_ref(),
            )?,
        )
    } else {
        None
    };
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
        let mask = match scores {
            Scores::Plain => None,
            Scores::Rows { distinct, .. } => Some(operands[if distinct { i } else { 0 }].clone()),
            Scores::Chunks { global: true, .. } if i == 1 => None,
            Scores::Chunks { .. } => chunk.clone(),
            Scores::Explicit { shared_bias } => {
                let (name, dtype) = [("keep", DataType::Bool), ("bias", DataType::Float32)][i];
                let heads = if i == 1 && shared_bias {
                    1.into()
                } else {
                    g.symbol(name)?
                };
                Some(g.input(name, dtype, vec![1.into(), heads, 1.into(), length])?)
            }
        };
        let y = next.attention_with_options(&mut g.ops(), &q, rule, mask.as_ref())?;
        g.output(&format!("y{i}"), &y)?;
    }
    g.kv_state_output("next", &next)?;
    Ok(g.finish()?)
}

fn region_with(
    left: [Option<i64>; 2],
    scale: [f32; 2],
    caps: [Option<f32>; 2],
    scores: Scores,
) -> anyhow::Result<KvRowRegion> {
    let graph = build_graph(left, scale, caps, scores)?;
    let input = NativeKvInput {
        input: graph.inputs()[0],
        capacity: (EDGE + 2).try_into()?,
    };
    if matches!(scores, Scores::Chunks { .. }) {
        // Computed rules use the invocation proof for their helper nodes.
        let plan =
            nxrt_ir::state::NativeStateGraph::new(graph, &[input]).map_err(anyhow::Error::msg)?;
        let mut partition = plan.partition_kv_rows().expect("same-chunk reader");
        assert_eq!(partition.regions.len(), 1);
        return Ok(partition.regions.pop().unwrap().0);
    }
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
    let region = region_with(left, scales, caps, Scores::Plain)?;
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
    assert_eq!(reader.runs_per_batch(), 1);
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
        assert_eq!(stats["q"].host_upload_bytes, 32);
        assert!(!stats.contains_key("q1"));
        if distinct {
            assert_eq!(stats["context1"].host_download_bytes, 32);
        } else {
            assert!(!stats.contains_key("context1"));
            assert_eq!(stats["context"].host_download_bytes, 32);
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
fn two_slots_span_a_32k_boundary() -> anyhow::Result<()> {
    boundary(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_reads_committed_32k_bank() -> anyhow::Result<()> {
    boundary(Some(metal()?))
}

fn check_shared_indices(store: &PagedKvStore, history: &PagedHistory) -> anyhow::Result<()> {
    use crate::invoke::allocation_observer;
    let width = EDGE / 16;
    let batch = 256;
    let layout = ReplicaLayout {
        blocks: width,
        blocks_per_sequence: width,
        batch,
        queries: batch,
    };
    let mut replica = store.host_replica(layout, &HostTensorAllocator::standalone())?;
    let inputs = vec![history.replica_input(NonZeroUsize::MIN); batch];
    let first = replica.bind(&inputs)?;
    assert_eq!(first.writes.pages, width);
    assert_eq!(indices(first.slot_mapping), vec![(EDGE - 2) as i32; batch]);
    let address = first.block_table.as_bytes().as_ptr();
    let (again, [total, largest]) = allocation_observer::requested_bytes(|| replica.bind(&inputs));
    let again = again?;
    assert_eq!(again.writes, ReplicaWrites::default());
    assert_eq!(again.block_table.as_bytes().as_ptr(), address);
    let table_bytes = batch * width * size_of::<i32>();
    assert!(
        total < 32 * 1024,
        "a repeated bind requested {total} bytes, largest {largest}, table {table_bytes}"
    );
    Ok(())
}

fn check_distant_windows(
    store: &PagedKvStore,
    history: &PagedHistory,
    plugin: Option<&Arc<PluginExecutionProvider>>,
) -> anyhow::Result<()> {
    let length = history.rows();
    let cols = length.div_ceil(16);
    let layout = ReplicaLayout {
        batch: 1,
        queries: 2,
        blocks: cols,
        blocks_per_sequence: cols,
    };
    let region = paired_bank(length, false, DataType::Bool, |_, _| {});
    // Each window can straddle at most two pages. The projected table and
    // shared Boolean mask only need four pages even at opposite ends.
    let budget = 4 * 256 + 4 * 4 + 4 * 16 + 32 + 64 + 16;
    let mut reader = boundary_reader(store, plugin, layout, region, budget)?;
    assert_eq!(reader.runs_per_batch(), 1);
    let mut keep = vec![1; length];
    keep[0] = 0;
    keep[length - 2..].fill(0);
    for (i, [a, b]) in [[2, length], [length, 2], [17, length], [2, length]]
        .into_iter()
        .enumerate()
    {
        let masks = [
            ("keep", KvRowMask::padding(&keep)),
            ("a", KvRowMask::ValidLength(&(a as i64).to_le_bytes())),
            ("b", KvRowMask::ValidLength(&(b as i64).to_le_bytes())),
        ];
        let feeds = KvRowInputs {
            rows: &[("q", &[0.; 8])],
            masks: &masks,
        };
        let (out, writes) = reader.read(&[(history, feeds)])?;
        if i == 0 {
            assert_eq!((writes.pages, writes.kv_bytes), (2, (16 + 15) * 16));
            assert_eq!(writes.index_bytes, 16);
            let mask = reader
                .binding_transfers()
                .find(|(name, _)| *name == "mask")
                .unwrap()
                .1;
            assert_eq!(mask.host_upload_bytes, 64);
        } else if i == 1 {
            assert_eq!(writes.kv_bytes, 0);
        }
        for (values, end) in out.contexts[0].iter().zip([a, b]) {
            let expected = match end {
                2 => [0., 0., 1., -1.],
                17 => [1., -1., 1., -1.],
                _ => [1., -1., 0., 0.],
            };
            assert_eq!(values, &expected.repeat(2));
        }
    }
    Ok(())
}

fn boundary(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    use nxrt_engine::native_decode::PagedChunk;
    let store = PagedKvStore::new(PagedKvCache::new_with_tensor_config(
        PageTensorConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 16,
            dtype: KvDType::F32,
        },
        EDGE / 16 + 2,
    ))?;
    let seed = region_with([Some(0); 2], [1.; 2], [None; 2], Scores::Plain)?;
    let session = store.bind(
        StateProgram::select(seed, &[&CpuExecutionProvider::new()?])?
            .program
            .unwrap(),
    );
    let head = store.start()?;
    let row = [
        ("q", &[0.; 4][..]),
        ("k", &[0.; 2][..]),
        ("v", &[1., -1.][..]),
    ];
    let pin = session
        .bind_batch(&[PagedChunk {
            handle: &head,
            expected: &head.version()?,
            steps: &vec![KvRowInputs::unmasked(&row); EDGE - 1],
        }])?
        .stage()?
        .pop()
        .unwrap()
        .staged?
        .publish_prefix((EDGE - 1).try_into()?)?;
    if plugin.is_none() {
        check_shared_indices(&store, pin.get())?;
    }
    check_distant_windows(&store, pin.get(), plugin.as_ref())?;
    let region = region_with(
        [None, Some(1)],
        [1.; 2],
        [None; 2],
        Scores::Chunks {
            size: 16,
            global: false,
            holes: false,
        },
    )?;
    let mut reader = boundary_reader(
        &store,
        plugin.as_ref(),
        ReplicaLayout {
            blocks: EDGE / 16 + 2,
            blocks_per_sequence: EDGE / 16 + 1,
            ..LAYOUT
        },
        region,
        632,
    )?;
    let values = [[17., -17.], [7., -7.]];
    let rows = values.each_ref().map(|v| [row[0], row[1], ("v", &v[..])]);
    let (mut staged, writes) = reader.stage_chunks([(
        reserve(&head),
        rows.each_ref().map(|r| KvRowInputs::unmasked(r)),
    )])?;
    let pending = staged.pop().unwrap();
    assert_eq!(writes.pages, 2);
    assert_eq!(writes.kv_bytes, 17 * 16);
    // Uniform scores. The last query of a chunk sees 16 or 2 keys.
    // The next query sees only itself despite sharing the final fork.
    let both = |x: f32| vec![x, -x, x, -x];
    assert_eq!(
        pending.contexts(),
        &[vec![both(2.), both(9.)], vec![both(7.), both(7.)]]
    );
    let accepted = pending.publish_prefix(1.try_into()?)?;
    assert_eq!(accepted.get().rows(), EDGE);
    assert_eq!(pin.get().rows(), EDGE - 1);
    assert_eq!(store.live_page_counts()?, (EDGE / 16 + 1, EDGE / 16 - 1));
    drop(pin);

    // A global sibling still needs the entire prefix. Measure the upload
    // against two independent graph inputs fed the exact same bias bytes.
    let biases = [EDGE + 1, EDGE + 2].map(|n| {
        let mut bias = vec![f32::NEG_INFINITY; n];
        bias[0] = 0.;
        bias[n - 1] = 0.;
        bias
    });
    let masks = biases.each_ref().map(|b| {
        let mask = KvRowMask::Additive([1, 1, 1, b.len()], b);
        [("a", mask), ("b", mask)]
    });
    for distinct in [true, false] {
        let input_count = 1 + usize::from(distinct);
        let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
            rows: &rows[i],
            masks: &masks[i][..input_count],
        });
        let region = region_with(
            [Some(0), None],
            [0.25, 0.5],
            [None; 2],
            Scores::Rows {
                dtype: DataType::Float32,
                distinct,
            },
        )?;
        let mut reader = boundary_reader(
            &store,
            plugin.as_ref(),
            ReplicaLayout {
                blocks: EDGE / 16 + 1,
                blocks_per_sequence: EDGE / 16 + 1,
                ..LAYOUT
            },
            region,
            2 * 1024 * 1024,
        )?;
        let (pending, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
        assert_eq!(
            pending[0].contexts(),
            &[vec![both(17.), both(9.)], vec![both(7.), both(4.)]]
        );
        let mut mask_bytes = 0;
        let mut lengths = 0;
        for (name, stats) in reader.binding_transfers() {
            if name.starts_with("mask") {
                mask_bytes += stats.host_upload_bytes;
            } else if name == "lengths" {
                lengths += stats.host_upload_bytes;
            }
        }
        assert_eq!(mask_bytes, (input_count * 2 * (EDGE + 16) * 4) as u64);
        assert_eq!(lengths, if distinct { 0 } else { 16 });
        drop(pending);

        // Hide only the final key in the second row. The local reader
        // sees no keys, while the global reader still sees key zero.
        let mut edited = biases[1].clone();
        edited[EDGE + 1] = f32::NEG_INFINITY;
        let mask = KvRowMask::Additive([1, 1, 1, edited.len()], &edited);
        let changed = [("a", mask), ("b", mask)];
        let next = [
            feeds[0],
            KvRowInputs {
                rows: &rows[1],
                masks: &changed[..input_count],
            },
        ];
        for _ in 0..2 {
            let (pending, _) = reader.stage_chunks([(reserve(&head), next)])?;
            assert_eq!(
                pending[0].contexts(),
                &[vec![both(17.), both(9.)], vec![both(0.), both(1.)]]
            );
            let total: u64 = reader
                .binding_transfers()
                .filter(|(name, _)| name.starts_with("mask"))
                .map(|(_, stats)| stats.host_upload_bytes)
                .sum();
            assert_eq!(total, mask_bytes + input_count as u64 * 4);
        }
    }
    super::groups::long_bank(&store, accepted.get(), plugin.as_ref())?;
    assert_eq!(&head.version()?, accepted.version());
    Ok(())
}

#[test]
fn projected_pages_preserve_logical_history() -> anyhow::Result<()> {
    projected_pages(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_projected_pages_preserve_logical_history() -> anyhow::Result<()> {
    projected_pages(Some(metal()?))
}

fn projected_pages(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    for token in 1..=31 {
        append(&cpu, &head, token as f32)?;
    }
    let prefix = head.pin()?;
    let placement = || match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let rows = [32., 33.].map(|x| [x, 1.]);
    let values = [32., 33.].map(|x| [x, -x]);
    let inputs: [_; 2] =
        std::array::from_fn(|i| [("q", &[0.; 4][..]), ("k", &rows[i]), ("v", &values[i])]);
    // On each head, give the old pages and the two live pages different
    // patterns. The second head of the last query is fully masked.
    let keeps = [32, 33].map(|n| {
        let mut bits = vec![0; n * 2];
        bits[n - 1] = 1;
        bits[2 * n - 2] = 1;
        bits
    });
    let biases = [32, 33].map(|n| {
        let mut values = vec![f32::NEG_INFINITY; n];
        values[n - 1] = 0.;
        values
    });
    let masks: [_; 2] = std::array::from_fn(|i| {
        [
            ("keep", KvRowMask::Boolean([1, 2, 1, 32 + i], &keeps[i])),
            ("bias", KvRowMask::Additive([1, 1, 1, 32 + i], &biases[i])),
        ]
    });
    // Both queries share one final history but need different slices.
    // A global sibling must retain the first page, even for aligned chunks.
    for (scores, left, width, mask_count) in [
        (Scores::Plain, [Some(2), Some(0)], 2, 0),
        (
            Scores::Chunks {
                size: 16,
                global: false,
                holes: false,
            },
            [None, Some(1)],
            1,
            0,
        ),
        (
            Scores::Chunks {
                size: 3,
                global: false,
                holes: false,
            },
            [None, Some(1)],
            2,
            0,
        ),
        (
            Scores::Chunks {
                size: 16,
                global: false,
                holes: true,
            },
            [None, Some(1)],
            1,
            1,
        ),
        (
            Scores::Chunks {
                size: 16,
                global: true,
                holes: false,
            },
            [None; 2],
            3,
            0,
        ),
        (
            Scores::Explicit { shared_bias: true },
            [Some(2), Some(0)],
            2,
            2,
        ),
    ] {
        let region = || region_with(left, [1., 0.5], [None; 2], scores);
        let reference = store.bind(
            StateProgram::select(region()?, &[&CpuExecutionProvider::new()?])?
                .program
                .unwrap(),
        );
        let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
            rows: &inputs[i],
            masks: &masks[i][..mask_count],
        });
        let layout = ReplicaLayout {
            blocks: width.max(2),
            blocks_per_sequence: width,
            ..LAYOUT
        };
        for bound in [false, true] {
            let mut reader = if bound {
                // A large caller ceiling must not reserve full-capacity masks
                // or page pools for a provably bounded reader.
                let ceiling = if width == 3 {
                    layout
                } else {
                    ReplicaLayout {
                        blocks: 2048,
                        blocks_per_sequence: 2048,
                        ..LAYOUT
                    }
                };
                let limit = if width == 1 && mask_count == 0 {
                    632
                } else {
                    2048
                };
                store.compile_bound_rows(ceiling, region()?, placement(), limit, false)?
            } else {
                store
                    .host_replica(layout, &HostTensorAllocator::standalone())?
                    .compile_rows(region()?, placement())?
            };
            let head = prefix.fork();
            let branch = prefix.fork();
            let (mut chunks, writes) = reader.stage_chunks([(reserve(&head), feeds)])?;
            let chunk = chunks.pop().unwrap();
            assert_eq!(writes.pages, width.max(2));
            let copied = if width == 3 { 33 } else { 17 };
            assert_eq!(writes.kv_bytes, copied * 16);
            for (actual, feed) in chunk.contexts().iter().zip(feeds) {
                let expected = reference.stage(reserve(&branch), feed)?.publish()?.contexts;
                assert_eq!(actual.len(), 2);
                for (got, want) in actual.iter().zip(expected) {
                    assert_eq!(got.len(), 4);
                    assert!(
                        got.iter().zip(&want).all(|(x, y)| (x - y).abs() < 5e-5),
                        "{got:?} vs {want:?}"
                    );
                }
            }
            if bound {
                let stats = reader
                    .binding_transfers()
                    .collect::<std::collections::HashMap<_, _>>();
                if width == 1 && mask_count == 0 {
                    assert_eq!(stats["lengths"].host_upload_bytes, 16);
                    assert!(!stats.contains_key("mask"));
                }
                if matches!(scores, Scores::Chunks { global: false, .. })
                    && (width > 1 || mask_count > 0)
                {
                    assert_eq!(stats["lengths"].host_upload_bytes, 16);
                    if mask_count > 0 {
                        assert!(stats.contains_key("mask"));
                        assert!(!stats.contains_key("mask1"));
                    } else {
                        assert_eq!(stats["bounds"].host_upload_bytes, 2 * 8);
                        assert!(!stats.contains_key("bounds1"));
                    }
                }
                if width == 2 && mask_count == 2 {
                    assert_eq!(stats["mask"].host_upload_bytes, 2 * 2 * 32);
                    assert_eq!(stats["mask1"].host_upload_bytes, 2 * 32 * 4);
                }
                if width == 3 {
                    assert_eq!(stats["bounds"].host_upload_bytes, 2 * 8);
                    assert_eq!(stats["lengths"].host_upload_bytes, 16);
                }
            }
            let accepted = chunk.publish_prefix(1.try_into()?)?;
            assert_eq!(accepted.get().rows(), 32);
            let full = accepted.get().export()?;
            assert_eq!(full.layers[0].value[0], 1.);
            assert_eq!(full.layers[0].value[62], 32.);
            assert_eq!(prefix.get().rows(), 31);
        }
    }
    let mut reader = store.compile_bound_rows(
        LAYOUT,
        region_with([Some(1), None], [1.; 2], [None; 2], Scores::Plain)?,
        placement(),
        2048,
        false,
    )?;
    let before = store.live_page_counts()?;
    let err = reader
        .stage_chunks([(
            reserve(&head),
            inputs.each_ref().map(|r| KvRowInputs::unmasked(r)),
        )])
        .err()
        .expect("global sibling needs three pages");
    assert!(
        err.to_string().contains("increase blocks_per_sequence"),
        "{err:#}"
    );
    assert_eq!(store.live_page_counts()?, before);
    Ok(())
}

#[test]
fn score_edges_share_only_equivalent_staging() -> anyhow::Result<()> {
    exercise_shared(None)
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_shared_scores_match_sequential_attention() -> anyhow::Result<()> {
    exercise_shared(Some(metal()?))
}

fn exercise_shared(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let prefix = append(&cpu, &head, 1.)?;
    let rows = [3., 9.].map(|x| [x, 1.]);
    let values = [3., 9.].map(|x| [x, -x]);
    let inputs: [_; 2] = std::array::from_fn(|i| {
        [
            ("q", &[0., 0., 1., 0.][..]),
            ("k", &rows[i]),
            ("v", &values[i]),
        ]
    });
    // One score input can feed two different windows in either order.
    // Serial readers reuse a scratch slot, but must refresh different rows.
    for (left, serial, distinct) in [
        ([Some(0), None], false, false),
        ([None, Some(1)], false, false),
        ([None; 2], false, false),
        ([None; 2], true, false),
        ([Some(0), None], true, false),
        ([None; 2], true, true),
        ([None; 2], false, true),
    ] {
        for dtype in [DataType::Bool, DataType::Float32] {
            let scores = Scores::Rows { dtype, distinct };
            let scales = if serial { [0.25; 2] } else { [0.25, 0.5] };
            let region = || region_with(left, scales, [Some(0.8); 2], scores);
            let reference = store.bind(
                StateProgram::select(region()?, &[&CpuExecutionProvider::new()?])?
                    .program
                    .unwrap(),
            );
            let left_differs = left[0] != left[1];
            let lengths = !serial && !distinct && left_differs;
            let row_bytes = 2 * 32 * if dtype == DataType::Bool { 1 } else { 4 };
            let ports = 1 + usize::from(distinct && !serial);
            let budget = 768
                + 16
                + 32
                + 32 * if serial { 1 } else { 2 }
                + 16 * usize::from(lengths)
                + row_bytes * ports;
            let placement = || match &plugin {
                Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
                None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
            };
            let shared_windows = serial && !distinct && left_differs;
            // Exactly enough space for the second context and two lengths,
            // one byte below that threshold, and the original serial budget.
            let extra = if shared_windows {
                &[0, 47, 48][..]
            } else {
                &[0][..]
            };
            for limit in std::iter::once(None).chain(extra.iter().map(|n| Some(budget + n))) {
                let combined = shared_windows && limit.is_none_or(|n| n == budget + 48);
                let mut reader = if let Some(limit) = limit {
                    store.compile_bound_rows(LAYOUT, region()?, placement(), limit, false)?
                } else {
                    store
                        .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
                        .compile_rows(region()?, placement())?
                };
                if plugin.is_some() {
                    assert!(
                        reader.graph().num_nodes() > 0
                            && reader.graph().nodes().values().all(is_plugin_fused_node)
                    );
                }
                for flip in [false, true] {
                    let make = |n, alternate| {
                        let shape = [1, 1, 1, n];
                        match (dtype, alternate) {
                            (DataType::Bool, false) => KvRowMask::Boolean(shape, &[1, 0, 1][..n]),
                            (DataType::Bool, true) => KvRowMask::Boolean(shape, &[0, 1, 0][..n]),
                            (_, false) => {
                                KvRowMask::Additive(shape, &[1., f32::NEG_INFINITY, 0.][..n])
                            }
                            (_, true) => KvRowMask::Additive(shape, &[-1., 0.5, -2.][..n]),
                        }
                    };
                    let masks = [2, 3].map(|n| [("a", make(n, flip)), ("b", make(n, !flip))]);
                    let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
                        rows: &inputs[i],
                        masks: &masks[i][..1 + usize::from(distinct)],
                    });
                    let branch = prefix.fork();
                    let (chunks, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
                    for (actual, feed) in chunks[0].contexts().iter().zip(feeds) {
                        let expected = reference.stage(reserve(&branch), feed)?.publish()?.contexts;
                        assert_eq!(actual.len(), 2);
                        for (got, want) in actual.iter().zip(expected) {
                            assert!(
                                got.iter().zip(&want).all(|(x, y)| (x - y).abs() < 3e-5),
                                "{dtype:?} {left:?} serial={serial} distinct={distinct}: {got:?} vs {want:?}"
                            );
                        }
                    }
                }
                let runs = if serial && (distinct || left_differs) && !combined {
                    2
                } else {
                    1
                };
                assert_eq!(reader.runs_per_batch(), runs);
                if limit.is_some() {
                    let stats = reader
                        .binding_transfers()
                        .collect::<std::collections::HashMap<_, _>>();
                    assert_eq!(stats["q"].host_upload_bytes, 64);
                    assert_eq!(stats.contains_key("lengths"), lengths || combined);
                    let masks: Vec<_> = stats
                        .iter()
                        .filter(|(k, _)| k.starts_with("mask"))
                        .collect();
                    assert_eq!(masks.len(), ports);
                    // Five live elements change when the input flips.
                    // Separate masks flip twice, even on a serial binding.
                    // Serial windows also switch between local and global.
                    let edits = if distinct {
                        10
                    } else if shared_windows && !combined {
                        if dtype == DataType::Bool { 8 } else { 10 }
                    } else {
                        5
                    };
                    assert_eq!(
                        masks.iter().map(|(_, v)| v.host_upload_bytes).sum::<u64>(),
                        (ports * row_bytes + edits * dtype.byte_size()) as u64,
                        "{dtype:?} {left:?} serial={serial} distinct={distinct} combined={combined}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn per_head_visibility_and_bias_match_sequential_attention() -> anyhow::Result<()> {
    exercise_scores(None)
}

fn exercise_scores(plugin: Option<Arc<PluginExecutionProvider>>) -> anyhow::Result<()> {
    let (store, cpu) = setup()?;
    let head = store.start()?;
    let prefix = append(&cpu, &head, 1.)?;
    let placement = || match &plugin {
        Some(ep) => InferenceSession::builder().execution_provider(ep.clone()),
        None => InferenceSession::builder().device(nxrt_session::DevicePreference::Cpu),
    };
    let rows = [3., 9.].map(|x| [x, 1.]);
    let values = [3., 9.].map(|x| [x, -x]);
    let inputs: [_; 2] = std::array::from_fn(|i| {
        [
            ("q", &[0., 0., 1., 0.][..]),
            ("k", &rows[i]),
            ("v", &values[i]),
        ]
    });
    for shared_bias in [true, false] {
        let region = || {
            region_with(
                [None, Some(1)],
                [0.25, 0.5],
                [None, Some(1.)],
                Scores::Explicit { shared_bias },
            )
        };
        let reference = store.bind(
            StateProgram::select(region()?, &[&CpuExecutionProvider::new()?])?
                .program
                .unwrap(),
        );
        // Pools, table, shared Q, two contexts, Boolean and FP32 bindings.
        let bias_heads = if shared_bias { 1 } else { 2 };
        let limit = 768 + 16 + 32 + 64 + 2 * 32 * (2 + 4 * bias_heads);
        let err = store
            .compile_bound_rows(LAYOUT, region()?, placement(), limit - 1, false)
            .err()
            .expect("budget must cover the head axis and element width");
        assert!(
            format!("{err:#}").contains(&format!("{limit} binding bytes")),
            "{err:#}"
        );
        for bound in [false, true] {
            let mut reader = if bound {
                store.compile_bound_rows(LAYOUT, region()?, placement(), limit, false)?
            } else {
                store
                    .host_replica(LAYOUT, &HostTensorAllocator::standalone())?
                    .compile_rows(region()?, placement())?
            };
            if plugin.is_some() {
                assert!(
                    reader.graph().num_nodes() > 0
                        && reader.graph().nodes().values().all(is_plugin_fused_node)
                );
            }
            let hidden = f32::NEG_INFINITY;
            for flip in [false, true] {
                // Alternate between broadcast and per-head operands on
                // the same bindings. The last head can be fully hidden.
                let h = if flip { 1 } else { 2 };
                let n = if flip { 2 } else { 1 };
                let b = if shared_bias { 1 } else { n };
                let bias = [100., -0.5, 0.7, 0., hidden, hidden];
                let masks = [
                    [
                        (
                            "keep",
                            KvRowMask::Boolean([1, h, 1, 2], &[1, 0, 0, 1][..2 * h]),
                        ),
                        ("bias", KvRowMask::Additive([1, 1, 1, 2], &[0.5, -1.])),
                    ],
                    [
                        (
                            "keep",
                            KvRowMask::Boolean([1, n, 1, 3], &[1, 0, 1, 0, 0, 0][..3 * n]),
                        ),
                        ("bias", KvRowMask::Additive([1, b, 1, 3], &bias[..3 * b])),
                    ],
                ];
                let feeds: [_; 2] = std::array::from_fn(|i| KvRowInputs {
                    rows: &inputs[i],
                    masks: &masks[i],
                });
                let branch = prefix.fork();
                let (chunks, _) = reader.stage_chunks([(reserve(&head), feeds)])?;
                assert_eq!(chunks[0].contexts().len(), 2);
                for (actual, feed) in chunks[0].contexts().iter().zip(feeds) {
                    let expected = reference.stage(reserve(&branch), feed)?.publish()?.contexts;
                    assert_eq!(actual.len(), 2);
                    for (got, want) in actual.iter().zip(expected) {
                        assert_eq!(got.len(), 4);
                        assert!(
                            got.iter().zip(&want).all(|(x, y)| (x - y).abs() < 3e-5),
                            "{got:?} vs {want:?}"
                        );
                    }
                }
                assert_eq!(&head.version()?, prefix.version());
            }
            if bound {
                let stats = reader
                    .binding_transfers()
                    .collect::<std::collections::HashMap<_, _>>();
                assert!(!stats.contains_key("lengths"));
                assert_eq!(stats["mask"].host_upload_bytes, 2 * 2 * 32 + 2 + 3);
                assert_eq!(
                    stats["mask1"].host_upload_bytes,
                    (2 * 32 * 4 * bias_heads + if shared_bias { 0 } else { 2 * 4 }) as u64
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_per_head_visibility_and_bias_match_sequential_attention() -> anyhow::Result<()> {
    exercise_scores(Some(metal()?))
}

#[test]
#[ignore = "requires exclusive Drift Metal placement"]
fn metal_compact_prefixes_preserve_window_and_scores() -> anyhow::Result<()> {
    exercise_policies(Some(metal()?))
}
