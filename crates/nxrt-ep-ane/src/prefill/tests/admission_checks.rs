use super::*;

#[test]
fn staging_counters_are_opt_in_and_shared_across_specializations() -> Result<()> {
    let counters = Counters::default();
    let a = NodeId(7);
    let b = NodeId(3);
    assert!(counters.staging_counter(a).is_none());
    counters.track_staging([a, b])?;
    let first = counters.staging_counter(a).unwrap();
    let next = counters.staging_counter(a).unwrap();
    first.fetch_add(128, Ordering::Relaxed);
    next.fetch_add(32, Ordering::Relaxed);
    assert!(counters.track_staging([a]).is_err());
    assert_eq!(counters.region_staged_bytes(a), Some(160));
    assert_eq!(counters.region_staged_bytes(b), Some(0));
    assert_eq!(counters.region_staged_bytes(NodeId(0)), None);
    Ok(())
}

#[test]
fn only_native_program_resource_denials_are_recoverable() {
    use objc2_foundation::{NSDictionary, NSError, NSNumber, NSString};
    let native = |domain: &str, code, stage, status| {
        let stage = NSNumber::numberWithInteger(stage);
        let status = NSNumber::numberWithInteger(status);
        let info = NSDictionary::from_slices(
            &[
                &*NSString::from_str("_ANEErrorLoadStage"),
                &*NSString::from_str("_ANEErrorUnderlyingStatus"),
            ],
            &[stage.as_ref(), status.as_ref()],
        );
        // SAFETY: keys are NSStrings and both NSNumber values are Objective-C objects.
        let ns = unsafe {
            NSError::errorWithDomain_code_userInfo(&NSString::from_str(domain), code, Some(&info))
        };
        ane::Error::Ane(ane::AneError::NSError(ns))
    };
    let compile = |cause| ane::Error::Compilation {
        operations: "linear".into(),
        source: Box::new(cause),
    };
    let domain = "com.apple.appleneuralengine";
    assert!(program_capacity_error(&compile(native(domain, 54, 4, 5))));
    assert!(!program_capacity_error(&native(domain, 54, 4, 5)));
    for cause in [
        native("other", 54, 4, 5),
        native(domain, 55, 4, 5),
        native(domain, 54, 3, 5),
        native(domain, 54, 4, 6),
        ane::Error::Ane(ane::AneError::NSError(NSError::new(
            54,
            &NSString::from_str(domain),
        ))),
        ane::Error::Metadata("no ANE resources"),
    ] {
        assert!(!program_capacity_error(&compile(cause)));
    }
}

#[test]
fn pipeline_savings_follow_grant_order_and_stop_at_unbound_ranks() {
    let counters = Counters::default();
    let record = |rank, gain| {
        counters
            .pipeline_candidates
            .lock()
            .unwrap()
            .insert(rank, gain);
    };
    record(2, 3.);
    assert!(counters.pipeline_savings_us().is_empty());
    record(0, 5.);
    assert_eq!(counters.pipeline_savings_us(), [5.]);
    assert_eq!(counters.pipeline_candidates(), 2);
    record(1, 4.);
    assert_eq!(counters.pipeline_savings_us(), [5., 4., 3.]);
}

#[test]
fn static_and_admitted_banks_rank_incremental_savings_before_binding() -> Result<()> {
    use nxrt_ir::{TensorData, WeightRef, static_shape};
    use std::num::NonZeroUsize;
    let p = Profile {
        min_rows: NonZeroUsize::new(2).unwrap(),
        dispatch_us: 1.,
        staging_gb_s: 100.,
        ..profile()
    };
    let mut g = Graph::new();
    g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
    let x = g.create_value(DataType::Float32, static_shape([512, 512]));
    g.add_input(x);
    let mut ids = Vec::new();
    for hidden in [512, 1024, 1024, 2048] {
        let (mut node, _) = fixture();
        node.attributes
            .insert("N_ff".into(), Attribute::Int(hidden as i64));
        let mut inputs = vec![Some(x)];
        for dims in [[hidden, 16, 18], [hidden, 16, 18], [512, hidden / 32, 18]] {
            let w = g.create_value(DataType::Uint8, static_shape(dims));
            g.set_initializer(
                w,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Uint8,
                    dims.to_vec(),
                    vec![0; dims.iter().product()],
                ))),
            );
            inputs.push(Some(w));
        }
        let out = g.create_value(DataType::Float32, static_shape([512, 512]));
        node.set_inputs(inputs);
        node.set_outputs(vec![Some(out)]);
        ids.push(g.insert_node(node));
        g.add_output(out);
    }
    for budget in [ProjectionBudget::Extra(2), ProjectionBudget::Target(6)] {
        let (spare, winners) = p.parallel_plan(&g, budget);
        assert_eq!(spare, 2);
        assert_eq!(winners, [ids[1], ids[3]].into());
        let mut cache = LocalCache {
            pending_splits: winners,
            ..Default::default()
        };
        for i in [0, 2, 3, 1] {
            let region = Region::from_graph(&g, g.node(ids[i]), 512).unwrap();
            assert_eq!(
                cache.reserve_split(p, ids[i], &region, spare)?.is_some(),
                matches!(i, 1 | 3)
            );
        }
    }
    let offers = p.estimate_regions(&g, NonZeroUsize::new(512).unwrap())?;
    assert_eq!(offers.len(), 4);
    assert!(offers[0].pipeline_saved_us > 0.);
    assert!(offers[1].pipeline_saved_us > offers[0].pipeline_saved_us);
    assert!(offers[3].pipeline_saved_us > offers[1].pipeline_saved_us);
    // One tile cannot overlap, but still pays for a second launch.
    // Keep that negative delta until after weighting and never charge
    // a length that the host executes instead.
    let priced = |short, weight| {
        p.estimate_regions_with_pipeline_mix(
            &g,
            NonZeroUsize::new(512).unwrap(),
            &[
                (
                    NonZeroUsize::new(short).unwrap(),
                    std::num::NonZeroU32::new(weight).unwrap(),
                ),
                (NonZeroUsize::new(512).unwrap(), std::num::NonZeroU32::MIN),
            ],
        )
    };
    let mixed = priced(128, 1)?;
    for (a, b) in offers.iter().zip(&mixed) {
        assert_eq!(a.prefill_saved_us, b.prefill_saved_us);
        assert_eq!(
            b.pipeline_saved_us,
            (a.pipeline_saved_us - p.dispatch_us) / 2.
        );
    }
    assert!(priced(128, 1000)?.iter().all(|o| o.pipeline_saved_us == 0.));
    assert!(
        priced(1, 1)
            .unwrap_err()
            .to_string()
            .contains("pipeline prompt length")
    );
    let gated = Profile {
        min_rows: NonZeroUsize::new(129).unwrap(),
        ..p
    };
    let sparse = gated.estimate_regions_with_pipeline_mix(
        &g,
        NonZeroUsize::new(512).unwrap(),
        &[128, 512].map(|n| (NonZeroUsize::new(n).unwrap(), std::num::NonZeroU32::MIN)),
    )?;
    assert_eq!(
        sparse[0].pipeline_saved_us,
        offers[0].pipeline_saved_us / 2.
    );
    // Omit the most profitable bank. Rank the remaining banks
    // independently of both the offer order and lazy binding order.
    let admission = Admission::default();
    admission.commit(offers[..3].iter().rev())?;
    let pool = ProgramPool::with_prefill_pipelines(NonZeroUsize::MIN);
    let counters = Counters::default();
    for i in [0, 2, 1, 3] {
        let id = ids[i];
        // A one-tile request binds first. It has no local overlap,
        // but cannot revoke the grant for later long prompts.
        let region = Region::from_graph(&g, g.node(id), 128).unwrap();
        assert_eq!(p.pipeline_saved_us(&region), 0.);
        let banks: [_; 3] = std::array::from_fn(|_| nxrt_ir::TensorBytes::from(vec![1; 16]));
        let key = BankKey::new(&region, &banks);
        let Some(slot) = admission.bind(id, offers[i].weight_bytes.get(), &key)? else {
            assert_eq!(i, 3);
            continue;
        };
        let insufficient = Profile {
            max_program_bytes: 1,
            ..p
        };
        assert!(matches!(
            slot.pool_mode(insufficient, &region, &counters)?,
            PoolMode::Shared
        ));
        let bank = pool.bind(
            id,
            &key,
            SharedProgram {
                exact_prefill: None,
                banks: banks.into(),
                surfaces: Some(Arc::default()),
                compiled: Arc::default(),
                programs: Default::default(),
                pairing: None,
                tile: p.tile_rows.get(),
                blockwise: false,
                decode: false,
            },
            slot.pool_mode(p, &region, &counters)?,
        )?;
        assert_eq!(bank.compiled.split.is_some(), i == 1);
    }
    assert_eq!(
        counters.pipeline_savings_us(),
        [1, 2, 0].map(|i| offers[i].pipeline_saved_us)
    );
    admission.verify_bindings()
}

#[test]
fn split_columns_read_each_original_row_without_repacking() {
    assert_eq!(
        hidden_slices(8960, Format::Q4_0).collect::<Vec<_>>(),
        [0..4480, 4480..8960]
    );
    let odd = hidden_slices(8448, Format::Q4K).collect::<Vec<_>>();
    assert_eq!(odd, [0..4352, 4352..8448]);
    let mut raw = vec![0u8; 6 * 18];
    for (i, block) in raw.chunks_exact_mut(18).enumerate() {
        block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        block[2..].fill((i as u8 + 8) * 17);
    }
    let (codes, scales) = signed_slice(&raw, [3, 64], 1..3, 32..64).unwrap();
    assert_eq!(scales, [1., 1.]);
    assert_eq!(&codes[..16], &[0x33; 16]);
    assert_eq!(&codes[16..], &[0x55; 16]);
    let slice = decode_slice(Format::Q4_0, &raw, [3, 64], 1..3, 32..64).unwrap();
    for (i, value) in slice.iter().enumerate() {
        assert_eq!(value.to_f32(), if i < 32 { 3. } else { 5. });
    }
    assert!(decode_slice(Format::Q4_0, &raw, [3, 64], 0..3, 16..48).is_err());
    assert!(decode_slice(Format::Q4_0, &raw, [3, 64], 1..4, 0..32).is_err());
}

#[test]
fn signed_constants_validate_span_and_actual_fp16_products() {
    let mut b = [0x99; 18];
    b[..2].copy_from_slice(&f16::MAX.to_le_bytes());
    assert!(signed_slice(&b, [1, 32], 0..1, 0..32).is_ok());
    assert!(signed_slice(&b[1..], [1, 32], 0..1, 0..32).is_err());
    assert!(signed_slice(&b, [1, 32], 0..1, 1..32).is_err());
    for byte in [0x9a, 0xa9, 0x09, 0x90] {
        b[2] = byte;
        assert!(signed_slice(&b, [1, 32], 0..1, 0..32).is_err());
    }
    b[..2].copy_from_slice(&f16::NAN.to_le_bytes());
    assert!(signed_slice(&b, [1, 32], 0..1, 0..32).is_err());
}

#[test]
fn q4_0_narrowing_matches_scalar_for_every_half_scale() {
    let mut block = [0u8; 18];
    for (i, pair) in block[2..].iter_mut().enumerate() {
        *pair = ((15 - i) << 4 | i) as u8;
    }
    for bits in 0..=u16::MAX {
        block[..2].copy_from_slice(&bits.to_le_bytes());
        let mut values = [0f32; 32];
        nxrt_quantization::dequantize_gguf_rows(Format::Q4_0, &block, 1, 32, &mut values).unwrap();
        let expected = values.map(f16::from_f32);
        let bank = decode_slice(Format::Q4_0, &block, [1, 32], 0..1, 0..32);
        if expected.iter().all(|v| v.is_finite()) {
            assert_eq!(
                bank.unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected.map(f16::to_bits),
                "scale bits {bits:#06x}"
            );
        } else {
            assert!(bank.is_err(), "scale bits {bits:#06x}");
        }
    }
}

#[test]
fn mapped_bank_uses_exact_rows_including_a_partial_final_tile() {
    let mut src = vec![0u8; 513 * 18];
    for row in src.chunks_exact_mut(18) {
        row[..2].copy_from_slice(&f16::ONE.to_le_bytes());
        row[2..].fill(0x99);
    }
    let bank = decode_slice(Format::Q4_0, &src, [513, 32], 0..513, 0..32).unwrap();
    assert_eq!(bank.len(), 513 * 32);
    assert!(bank.iter().all(|&x| x == f16::ONE));
    assert!(decode_slice(Format::Q4_0, &src[1..], [513, 32], 0..513, 0..32).is_err());
    src[..2].copy_from_slice(&f16::INFINITY.to_le_bytes());
    assert!(decode_slice(Format::Q4_0, &src, [513, 32], 0..513, 0..32).is_err());
}

#[test]
fn arithmetic_and_geometry_are_binding() {
    let (mut op, mut shapes) = fixture();
    op.attributes
        .insert("block_layout_version".into(), Attribute::Int(2));
    assert!(Region::parse(&op, &shapes).is_none());
    op.attributes
        .insert("block_layout_version".into(), Attribute::Int(1));
    assert!(Region::parse(&op, &shapes).is_some());
    shapes[3][1] -= 1;
    assert!(Region::parse(&op, &shapes).is_none());
    shapes[3][1] += 1;
    op.attributes.insert(
        "activation_arithmetic".into(),
        Attribute::String(b"q8_0".to_vec()),
    );
    assert!(Region::parse(&op, &shapes).is_none());
}

#[test]
fn siblings_share_identical_mappings_only() {
    let (op, shapes) = fixture();
    let region = Region::parse(&op, &shapes).unwrap();
    let pool = ProgramPool::default();
    let bind_at = |pool: &ProgramPool, node, v, tile, blockwise| {
        let banks: [_; 3] = std::array::from_fn(|_| nxrt_ir::TensorBytes::from(vec![v; 16]));
        let key = BankKey::new(&region, &banks);
        pool.bind(
            nxrt_ir::NodeId(node),
            &key,
            SharedProgram {
                exact_prefill: None,
                banks: banks.into(),
                surfaces: pool.pairing.is_none().then(Arc::default),
                compiled: Arc::default(),
                programs: Default::default(),
                pairing: pool.pairing.clone(),
                tile,
                blockwise,
                decode: true,
            },
            PoolMode::Serial,
        )
    };
    let bind = |v, tile, blockwise| bind_at(&pool, 3, v, tile, blockwise);
    let first = bind(1, 128, false).unwrap();
    let bytes = std::num::NonZeroUsize::new(48).unwrap();
    let shorter = pool.prefix_view(&[(3, bytes)], &[(7, bytes)]).unwrap();
    let prefix = bind_at(&shorter, 7, 1, 128, false).unwrap();
    assert!(Arc::ptr_eq(&first.compiled, &prefix.compiled));
    assert!(bind_at(&shorter, 7, 2, 128, false).is_err());
    assert!(bind_at(&shorter, 3, 1, 128, false).is_err());
    let sibling = bind(1, 128, false).unwrap();
    assert!(Arc::ptr_eq(&first.compiled, &sibling.compiled));
    assert!(!Arc::ptr_eq(
        first.surfaces.as_ref().unwrap(),
        sibling.surfaces.as_ref().unwrap()
    ));
    let paired = ProgramPool::with_decode_pairing(std::num::NonZeroU16::MIN);
    let a = bind_at(&paired, 3, 1, 128, false).unwrap();
    let b = bind_at(&paired, 3, 1, 128, false).unwrap();
    assert!(Arc::ptr_eq(&a, &b));
    assert!(bind(2, 128, false).is_err());
    assert!(bind(1, 64, false).is_err());
    assert!(bind(1, 128, true).is_err());
}

#[test]
fn pipeline_grant_is_shared_across_siblings_and_prefixes() -> Result<()> {
    use std::num::NonZeroUsize;
    let pool = ProgramPool::with_prefill_pipelines(NonZeroUsize::MIN);
    let mut p = profile();
    p.min_rows = NonZeroUsize::new(2).unwrap();
    let r = Region {
        k: 2048,
        n: 2048,
        rows: 512,
        op: Operation::SwiGlu {
            hidden: 4096,
            formats: [Format::Q4_0; 3],
        },
    };
    let bind = |pool: &ProgramPool, id, parallel: bool| {
        let banks: [_; 3] = std::array::from_fn(|_| nxrt_ir::TensorBytes::from(vec![1; 16]));
        let key = BankKey::new(&r, &banks);
        pool.bind(
            nxrt_ir::NodeId(id),
            &key,
            SharedProgram {
                exact_prefill: None,
                banks: banks.into(),
                surfaces: Some(Arc::default()),
                compiled: Arc::default(),
                programs: Default::default(),
                pairing: None,
                tile: p.tile_rows.get(),
                blockwise: false,
                decode: false,
            },
            if parallel {
                PoolMode::Pipeline {
                    rank: 0,
                    schedule: parallel::Schedule::Pipeline,
                }
            } else {
                PoolMode::Serial
            },
        )
    };
    let bytes = NonZeroUsize::new(48).unwrap();
    let view = pool.prefix_view(&[(1, bytes)], &[(9, bytes)])?;
    let first = bind(&view, 9, true)?;
    assert!(first.compiled.split.is_some());
    let sibling = bind(&pool, 1, true)?;
    assert!(Arc::ptr_eq(&first.compiled, &sibling.compiled));
    assert!(!Arc::ptr_eq(
        first.surfaces.as_ref().unwrap(),
        sibling.surfaces.as_ref().unwrap()
    ));
    assert!(bind(&pool, 1, false).is_err());
    assert!(bind(&pool, 2, true)?.compiled.split.is_none());
    Ok(())
}

#[test]
fn cache_ignores_batch_size_but_separates_weights_and_geometry() {
    let (op, shapes) = fixture();
    let mut r = Region::parse(&op, &shapes).unwrap();
    let banks: [_; 3] = std::array::from_fn(|i| nxrt_ir::TensorBytes::from(vec![i as u8; 16]));
    let key = BankKey::new(&r, &banks);
    r.rows = 1;
    assert!(key == BankKey::new(&r, &banks.clone()));
    let mut other = banks.clone();
    other[1] = vec![9; 16].into();
    assert!(key != BankKey::new(&r, &other));
    r.k *= 2;
    assert!(key != BankKey::new(&r, &banks));
    r.k /= 2;
    let Operation::SwiGlu {
        ref mut formats, ..
    } = r.op
    else {
        panic!()
    };
    formats[0] = Format::Q8_0;
    assert!(key != BankKey::new(&r, &banks));
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurface access"]
fn workers_share_compilation_and_reuse_only_their_own_ports() -> Result<()> {
    const K: usize = 64;
    const TILE: usize = 128;
    let pool = ProgramPool::default();
    let worker = |value: f32| -> Result<_> {
        let counters = Counters::default();
        let surfaces = Arc::default();
        let mut bindings = vec![];
        for layer in 1..=5 {
            // Grow the output independently of the input, then reuse
            // the larger surface for narrower banks as well.
            let region = Region {
                rows: TILE,
                k: K,
                n: if layer % 2 == 0 { 2 * K } else { K },
                op: Operation::Linear(Format::Q8_0),
            };
            // Each row projects column zero with a different layer gain.
            let mut row = [0u8; 68];
            row[..2].copy_from_slice(&f16::ONE.to_le_bytes());
            row[2] = layer as u8;
            let banks = [nxrt_ir::TensorBytes::from(row.repeat(region.n))];
            let key = BankKey::new(&region, &banks);
            let program = pool.bind(
                nxrt_ir::NodeId(layer),
                &key,
                SharedProgram {
                    exact_prefill: None,
                    banks: banks.into(),
                    surfaces: Some(Arc::clone(&surfaces)),
                    compiled: Arc::default(),
                    programs: Default::default(),
                    pairing: None,
                    tile: TILE,
                    blockwise: false,
                    decode: false,
                },
                PoolMode::Serial,
            )?;
            let bound = program.bind_procedures(&region, &counters)?;
            bindings.push(bound);
        }
        let mut addresses = vec![];
        // Exercise even the first binding after its slot was replaced.
        let ports = surfaces.lock().unwrap();
        for (i, bound) in bindings.iter().enumerate() {
            let layer = i + 1;
            let full = &bound[0];
            full.input.as_f32_slice_mut().map_err(error)?.fill(value);
            full.run().map_err(error)?;
            let output = &full.outputs[0];
            assert!(
                output
                    .as_f32_slice()
                    .map_err(error)?
                    .iter()
                    .all(|&v| v == value * layer as f32)
            );
            addresses.push((
                full.input.base_address().as_ptr() as usize,
                output.base_address().as_ptr() as usize,
            ));
        }
        assert_eq!(addresses[0].0, addresses[1].0);
        assert_ne!(addresses[0].1, addresses[1].1);
        assert!(addresses[1..].iter().all(|a| a == &addresses[1]));
        let bytes = TILE * K * 4;
        // One input and two output allocations. Four input reuses and
        // three output reuses of widths K, 2K and K.
        assert_eq!(counters.surface_bytes(), (4 * bytes, 8 * bytes));
        drop(ports);
        Ok((counters.snapshot().0, addresses[1], surfaces))
    };
    std::thread::scope(|scope| {
        let peer = scope.spawn(|| worker(-2.));
        let (a, left, _owner) = worker(1.)?;
        let (b, right, _peer) = peer.join().unwrap()?;
        assert_eq!(a + b, 5);
        assert_ne!(left.0, right.0);
        assert_ne!(left.1, right.1);
        Ok(())
    })
}

#[test]
#[ignore = "requires Apple Neural Engine and IOSurface access"]
fn shared_swiglu_handles_partial_tiles_and_decode() -> Result<()> {
    for blockwise in [false, true] {
        run_shared_swiglu(blockwise, false, false)?;
        run_shared_swiglu(blockwise, true, false)?;
        run_shared_swiglu(blockwise, false, true)?;
    }
    Ok(())
}
