use super::*;

#[test]
fn linear_surface_layout_preserves_elements_and_prices_only_bindable_tiles() {
    assert_eq!(output_layout(33, 64), Some([33, 64]));
    assert_eq!(output_layout(128, 260), Some([2080, 16]));
    assert_eq!(output_layout(17, 17), None);
    assert_eq!(output_layout(usize::MAX, 17), None);
    let region = Region {
        rows: 84,
        k: 8192,
        n: 260,
        op: Operation::Linear(Format::Q8_0),
    };
    let mut p = Profile {
        linear_prefill: true,
        host_gflops: 1.,
        ..profile()
    };
    let op = Node::new(NodeId(0), "BlockQuantizedMatMul", vec![], vec![]);
    assert!(p.select(&op, &region));
    let nz = |n| std::num::NonZeroUsize::new(n).unwrap();
    p.exact_prefill = ExactPrefill::new(&[nz(128), nz(83)]);
    assert!(p.validate().is_err());
    p.min_rows = nz(2);
    p.validate().unwrap();
    // A 260-column output is dense at 128 rows but not at 83.
    assert!(p.shapes(&region).is_none());
    let baseline = p.savings_us(&op, &region);
    p.exact_prefill = ExactPrefill::new(&[nz(128), nz(84)]);
    assert!(p.shapes(&region).is_some());
    assert!(p.savings_us(&op, &region) > baseline);
    p.tile_rows = std::num::NonZeroUsize::new(127).unwrap();
    assert!(p.validate().is_err());
    assert!(!p.select(&op, &region));
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurface access"]
fn shared_linear_publishes_only_valid_rows() -> Result<()> {
    let exact =
        ExactPrefill::new(&[433, 379, 307, 84].map(|n| std::num::NonZeroUsize::new(n).unwrap()));
    check_linear_bank::<64, 32>(Format::Q8_0, 433, exact, false)?;
    check_linear_bank::<64, 32>(Format::Q8_0, 128, None, true)?;
    check_linear_rows::<64, 32>(Format::Q4_0, 128)?;
    check_linear_rows::<64, 32>(Format::Q8_0, 224)?;
    check_linear_rows::<64, 32>(Format::Q8_0, 320)?;
    check_linear_rows::<64, 17>(Format::Q4_0, 256)?;
    check_linear_rows::<8192, 260>(Format::Q8_0, 192)
}

#[test]
fn placement_prices_the_whole_projection_schedule() {
    assert_eq!(
        procedure_widths(128, true).collect::<Vec<_>>(),
        [128, 96, 64, 32, 1]
    );
    assert_eq!(
        procedure_widths(192, false).collect::<Vec<_>>(),
        [192, 160, 128, 64]
    );
    assert_eq!(executed_rows(336, 192, false), 352);
    let plan = |rows, tile, decode| {
        procedure_widths(tile, decode)
            .zip(tiles::schedule(rows, tile, decode).0)
            .flat_map(|(w, n)| std::iter::repeat_n(w, n))
            .collect::<Vec<_>>()
    };
    assert_eq!(plan(247, 224, false), [192, 64]);
    assert_eq!(plan(672, 320, false), [288, 288, 96]);
    assert_eq!(plan(1536, 416, false), [384; 4]);
    assert_eq!(executed_rows(471, 224, false), 480);
    assert_eq!(plan(225, 224, true), [224, 1]);
    assert_eq!(plan(384, 224, false), [192, 192]);
    assert_eq!(
        procedure_widths(160, true).collect::<Vec<_>>(),
        [160, 128, 96, 64, 1]
    );
    assert_eq!(
        procedure_widths(256, false).collect::<Vec<_>>(),
        [256, 192, 128, 64]
    );
    for tile in [
        1, 17, 32, 33, 84, 96, 127, 128, 129, 160, 192, 256, 257, 384, 1024,
    ] {
        for decode in [true, false] {
            let widths = procedure_widths(tile, decode).collect::<Vec<_>>();
            assert!(
                widths.len() <= 4 + usize::from(decode) && widths.windows(2).all(|w| w[0] > w[1])
            );
            assert!(widths[1..].iter().all(|&w| w == 1 || w.is_multiple_of(32)));
        }
    }
    assert_eq!(executed_rows(129, 128, true), 129);
    assert_eq!(executed_rows(129, 128, false), 160);
    assert_eq!(executed_rows(182, 128, false), 192);
}

#[test]
fn mixed_root_converts_source_and_keeps_single_row_projection_on_host() {
    run_projection_root(ProjectionTrial::SingleRow);
}

#[test]
fn mixed_root_respects_a_distinct_fallback_in_the_same_domain() {
    run_projection_root(ProjectionTrial::DistinctFallback);
}

#[test]
fn mixed_root_keeps_the_projection_budget_and_propagates_a_failed_grant() {
    run_projection_root(ProjectionTrial::InsufficientCapacity);
    run_projection_root(ProjectionTrial::RefuseGrant);
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurface access"]
fn mixed_root_specializes_projection_between_host_kernels() {
    run_projection_root(ProjectionTrial::Hardware);
}

#[test]
#[ignore = "constructing the mixed provider probes the Neural Engine"]
fn residual_state_inventory_uses_the_registered_host_projection() {
    let host = Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap());
    let provider = MixedPrecisionProvider::new(host, profile()).unwrap();
    let (mut op, _) = fixture();
    op.op_type = residual::OP.into();
    op.extend_inputs([Some(ValueId(5))]);
    assert!(provider.create_node_run_state(&op, 1).unwrap().is_none());
}

#[test]
fn crossover_accounts_for_dispatch_staging_and_weight_storage() {
    let (op, mut shapes) = fixture();
    let p = profile();
    let long = Region::parse(&op, &shapes).unwrap();
    assert!(p.select(&op, &long));
    assert!(
        !Profile {
            min_rows: std::num::NonZeroUsize::new(129).unwrap(),
            ..p
        }
        .select(&op, &long)
    );
    shapes[0][1] = 1;
    assert!(!p.select(&op, &Region::parse(&op, &shapes).unwrap()));
    assert!(
        !Profile {
            staging_gb_s: 0.1,
            ..p
        }
        .select(&op, &long)
    );
    assert!(
        !Profile {
            max_program_bytes: 1024,
            ..p
        }
        .select(&op, &long)
    );
    assert!(
        Profile {
            ane_gflops: f64::NAN,
            ..p
        }
        .validate()
        .is_err()
    );
}
