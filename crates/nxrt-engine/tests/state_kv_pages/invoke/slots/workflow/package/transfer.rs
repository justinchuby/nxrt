//! A program switch and the first consumer forward have one publication point.
use super::*;
use std::num::NonZeroUsize;

const ONE: NonZeroUsize = NonZeroUsize::MIN;

#[test]
fn only_an_accepted_handoff_switches_the_writer() -> anyhow::Result<()> {
    let original = tempfile::tempdir()?;
    let root = original.path().join("stages");
    with_consumer(&root)?;
    let clean = tempfile::tempdir()?;
    let archive = clean.path().join("stages.nxrtpackage");
    pack(&root, &archive)?;
    original.close()?;

    let pages = pool(16)?;
    let mut opts = options(Arc::default())?;
    opts.owners.insert(
        "left".into(),
        KvOwner::with_store(16.try_into()?, Arc::new(pages.clone())).into(),
    );
    let [mut producer, mut consumer]: [_; 2] =
        ManagedWorkflow::open_package_group(&archive, &stages(), opts)?
            .try_into()
            .ok()
            .expect("two programs");
    let mut state = producer.start(&[])?;
    producer.run_tensors(&mut state, inputs(1.)?)?;
    let saved = producer.checkpoint(&state)?;
    let mut serial = producer.fork(&state)?;
    let live = pages.live_page_counts()?;
    let control = GenerationControl::new();
    let cancel = control.clone();
    let pending = producer
        .attempt(&mut state, ONE, control)?
        .advance_handoff(&mut consumer, inputs(2.)?)?;
    assert_eq!(pending.inspect(ONE, "average")?.bytes.len(), 16);
    assert!(cancel.cancel());
    assert!(
        pending
            .publish(ONE)
            .err()
            .expect("cancelled publication")
            .is::<nxrt_engine::GenerationCancelled>()
    );
    assert_eq!(pages.live_page_counts()?, live);

    // Accept only the local turn. The discarded switch cannot break lineage.
    let outputs = producer
        .attempt(&mut state, 2.try_into()?, GenerationControl::new())?
        .advance(&mut producer, inputs(2.)?)?
        .advance_handoff(&mut consumer, inputs(99.)?)?
        .publish(ONE)?;
    assert_eq!(outputs.len(), 1);
    assert_eq!(state.turn(), 2);
    drop(producer.fork_for_replay(&state, &saved)?);
    producer.run_tensors(&mut serial, inputs(2.)?)?;
    let expected = producer.run_tensors(&mut serial, inputs(3.)?)?;
    let outputs = producer
        .attempt(&mut state, ONE, GenerationControl::new())?
        .advance_handoff(&mut consumer, inputs(3.)?)?
        .publish(ONE)?;
    assert_eq!(state.turn(), 1);
    assert!(producer.fork(&state).is_err());
    assert!(consumer.fork_for_replay(&state, &saved).is_err());
    drop(producer);
    assert_eq!(
        outputs[0]["average"].to_vec_f32()?,
        expected["average"].to_vec_f32()?
    );
    for slot in ["left", "right"] {
        assert_eq!(
            state.export_kv(slot)?[1].to_vec_f32(),
            serial.export_kv(slot)?[1].to_vec_f32()
        );
    }
    consumer.run_tensors(&mut state, inputs(4.)?)?;
    assert_eq!(state.turn(), 2);
    Ok(())
}

#[test]
fn migration_prices_the_cut_before_staging_the_first_consumer_turn() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("stages");
    let mut doc = with_consumer(&root)?;
    let counts = StoreCounts::chunks();
    let source = KvOwner::with_store(16.try_into()?, counts.observe(pool(8)?));
    let reads = StoreCounts::chunks();
    let shared = KvOwner::with_store(16.try_into()?, reads.observe(pool(16)?));
    let open = |entry: Option<&str>, right: &KvOwner| {
        let mut opts = options(Arc::default())?;
        opts.owners.insert("left".into(), shared.clone().into());
        opts.owners.insert("right".into(), right.clone().into());
        ManagedWorkflow::open_package(&root, entry, opts)
    };
    let mut producer = open(None, &source)?;
    let mut state = producer.start(&[])?;
    producer.run_tensors(&mut state, inputs(1.)?)?;
    let mut sibling = producer.fork(&state)?;
    let mut separate = open(Some("next"), &source)?;
    let err = producer
        .attempt(&mut state, ONE, GenerationControl::new())?
        .advance_handoff(&mut separate, inputs(2.)?)
        .err()
        .unwrap();
    assert!(
        format!("{err:#}").contains("8 Host payload bytes"),
        "{err:#}"
    );

    let pages = pool(8)?;
    let owner = KvOwner::with_store(16.try_into()?, Arc::new(pages.clone()));
    let mut consumer = open(Some("next"), &owner)?;
    doc["pipeline"]["additional_workflows"]["next"]["slot_groups"]["history"]["recovery"]["branch_access"] =
        json!("denied");
    save(&root, &doc)?;
    let mut restricted = open(Some("next"), &owner)?;
    // Immediate installation remains permitted. Private evaluation needs
    // independent branch permission from the receiving program.
    drop(restricted.plan_migration(&mut state, 40)?);
    let before = counts.exported_bytes();
    for (program, budget, reason) in [
        (&mut restricted, 40, "denies branching"),
        (&mut consumer, 39, "40 Host payload bytes"),
    ] {
        let err = producer
            .attempt(&mut state, ONE, GenerationControl::new())?
            .advance_migrated(program, inputs(2.)?, budget)
            .err()
            .unwrap();
        assert!(format!("{err:#}").contains(reason), "{err:#}");
    }
    assert_eq!(counts.exported_bytes(), before);
    // Fail inside the destination graph after migrating and running its writers.
    let final_read = reads.reads() * 2;
    reads.fail_on_read(final_read);
    let err = producer
        .attempt(&mut state, ONE, GenerationControl::new())?
        .advance_migrated(&mut consumer, inputs(2.)?, 40)
        .err()
        .expect("injected reader failure");
    let reason = format!("{err:#}");
    assert!(reason.contains("injected failure after read"), "{reason}");
    assert_eq!(reads.reads(), final_read);
    assert_eq!(counts.exported_bytes() - before, 32);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    assert_eq!(state.turn(), 1);
    let expected = producer.run_tensors(&mut sibling, inputs(2.)?)?;
    let outputs = producer
        .attempt(&mut state, ONE, GenerationControl::new())?
        .advance_migrated(&mut consumer, inputs(2.)?, 40)?
        .publish(ONE)?;
    assert_eq!(
        outputs[0]["average"].to_vec_f32()?,
        expected["average"].to_vec_f32()?
    );
    assert_eq!(state.turn(), 1);
    for slot in ["left", "right"] {
        assert_eq!(
            state.export_kv(slot)?[1].to_vec_f32(),
            sibling.export_kv(slot)?[1].to_vec_f32()
        );
    }
    Ok(())
}
