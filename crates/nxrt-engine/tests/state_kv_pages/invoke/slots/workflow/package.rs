//! Move a closed package and compare its published values with explicit calls.
use super::weights::with_bias;
use super::*;
use nxrt_engine::managed::{ManagedEntrypoint, ManagedLoadOptions};
use nxrt_loader::proto::onnx::StringStringEntryProto;
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use prost::Message;
use serde_json::json;
use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

use nxrt_ir::state::KvHistory;
use nxrt_session::{
    SessionError,
    state::{HostTransferFootprint, KvBlocks, KvImport, KvRowStore, StoredKv},
};
use std::sync::atomic::AtomicBool;

struct ChangingStore {
    pool: PagedKvStore,
    block_rows: AtomicUsize,
    grown: AtomicBool,
    grow_after_forecast: AtomicBool,
    extra_scratch_after_import: u64,
    forecasts: AtomicUsize,
    imports: AtomicUsize,
}

impl ChangingStore {
    fn new(pool: PagedKvStore) -> Self {
        Self {
            pool,
            block_rows: 1.into(),
            grown: false.into(),
            grow_after_forecast: false.into(),
            extra_scratch_after_import: 0,
            forecasts: 0.into(),
            imports: 0.into(),
        }
    }
}

impl KvRowStore for ChangingStore {
    fn supports_replacements(&self) -> bool {
        true
    }
    fn import_footprint(&self, h: KvHistory) -> Result<HostTransferFootprint, SessionError> {
        self.forecasts.fetch_add(1, Ordering::Relaxed);
        let mut cost = self.pool.import_footprint(h)?;
        if self.grown.load(Ordering::Relaxed) {
            cost.retained_bytes += 32;
        }
        if self.grow_after_forecast.swap(false, Ordering::Relaxed) {
            self.grown.store(true, Ordering::Relaxed);
        }
        if self.imports.load(Ordering::Relaxed) > 0 {
            cost.scratch_bytes += self.extra_scratch_after_import;
        }
        Ok(cost)
    }
    fn check_exact_import(&self, h: KvHistory) -> Result<KvImport, SessionError> {
        self.pool.check_exact_import(h)?;
        Ok(
            std::num::NonZeroUsize::new(self.block_rows.load(Ordering::Relaxed))
                .map_or(KvImport::Pair, KvImport::Blocks),
        )
    }
    fn import_blocks(&self, source: KvBlocks<'_>) -> Result<Box<dyn StoredKv>, SessionError> {
        self.imports.fetch_add(1, Ordering::Relaxed);
        self.pool.import_blocks(source)
    }
    fn import(&self, h: KvHistory, pair: &[Tensor; 2]) -> Result<Box<dyn StoredKv>, SessionError> {
        self.imports.fetch_add(1, Ordering::Relaxed);
        self.pool.import(h, pair)
    }
}

#[derive(Debug, Default)]
struct Mappings(AtomicUsize, Arc<()>);

impl ExternalMappingAdmission for Mappings {
    fn reserve(
        &self,
        path: &Path,
        bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        assert!(path.ends_with("bias.bin"));
        assert_eq!(bytes, 8);
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(self.1.clone()))
    }
}

fn options(grants: Arc<Mappings>) -> anyhow::Result<ManagedLoadOptions> {
    Ok(ManagedLoadOptions {
        resources: cpu()?.into(),
        scope: ProcessorAllocationScope::standalone(4 * 1024 * 1024),
        allocator: HostTensorAllocator::standalone(),
        owners: Default::default(),
        capacity: 16.try_into()?,
        limits: Default::default(),
        mapping_admission: Some(grants),
    })
}

fn write_package(root: &Path) -> anyhow::Result<serde_json::Value> {
    fs::create_dir(root)?;
    fs::write(
        root.join("bias.bin"),
        [0.5f32, 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    fs::write(root.join("sum.onnx"), with_bias(sum_graph()?, "delta")?)?;
    fs::write(root.join("populate.onnx"), with_bias(pair_graph()?, "x")?)?;
    fs::write(
        root.join("inspect.onnx"),
        nxrt_loader::encode_model(&nxrt_loader::Model::new(&reader_graph()?))?,
    )?;
    let mut spec = serde_json::to_value(workflow()?)?;
    for (name, component) in spec["components"].as_object_mut().unwrap() {
        component["implementation"] = json!({"kind":"onnx", "artifact": format!("{name}.onnx")});
    }
    spec["inputs"]["seed"]["source"] = json!({"kind":"literal"});
    spec["inputs"]["seed"]["default"] = json!([3.0, 4.0]);
    spec["inputs"]["seed"]["required"] = json!(false);
    let doc = json!({"schema_version":"v2", "pipeline":{"workflow":spec}});
    save(root, &doc)?;
    Ok(doc)
}

#[path = "../../../../../src/test_support/workflow_package.rs"]
mod workflow_package;
use workflow_package::{pack, save};

fn inputs(delta: f32) -> anyhow::Result<nxrt_engine::PipelineTensors> {
    let mut inputs = request(delta)?.inputs;
    inputs.remove("seed");
    Ok(inputs)
}

#[test]
fn application_runs_opaque_loop_from_directory_and_archive() -> anyhow::Result<()> {
    use nxrt_engine::application::{ApplicationModel, Argument, Inputs};
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("loop");
    let mut doc = write_package(&root)?;
    doc["model"] = json!({"max_sequence_length": 2});
    save(&root, &doc)?;
    let archive = tmp.path().join("loop.nxrtpackage");
    pack(&root, &archive)?;
    let run = |app: &mut ApplicationModel| -> anyhow::Result<Vec<f32>> {
        let args = Inputs::from([
            (
                "increment".into(),
                Argument::Tensor(Tensor::from_f32(&[1, 1, 1, 2], &[1., 1.])?),
            ),
            (
                "query".into(),
                Argument::Tensor(Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?),
            ),
        ]);
        Ok(app.run(args)?["average"].to_vec_f32())
    };
    for path in [&archive, &root] {
        let mut app = ApplicationModel::open(path, Default::default())?;
        let mut inspected =
            nxrt_engine::application::InspectedModel::inspect(path, Default::default())?
                .resolve(None, None)?
                .prepare_application()?;
        assert_eq!(run(&mut inspected)?, [5.75, 8., 5.75, 8.]);
        // Zero query averages the two biased rows [5,7] and [6.5,9].
        for _ in 0..2 {
            assert_eq!(run(&mut app)?, [5.75, 8., 5.75, 8.]);
        }
    }
    Ok(())
}

fn with_consumer(root: &Path) -> anyhow::Result<serde_json::Value> {
    let mut doc = write_package(root)?;
    artifact_seed(root, &mut doc)?;
    let mut next = doc["pipeline"]["workflow"].clone();
    next.as_object_mut().unwrap().remove("components");
    for name in ["left", "right"] {
        next["slot_groups"]["history"]["binding"]["slots"][name]["initializer"] = json!("required");
    }
    next["steps"][0]["steps"][0]["component"] = json!("next_sum");
    let components = &mut doc["pipeline"]["workflow"]["components"];
    components["next_sum"] = components["sum"].clone();
    components["next_sum"]["implementation"]["artifact"] = json!("next.onnx");
    fs::copy(root.join("sum.onnx"), root.join("next.onnx"))?;
    doc["pipeline"]["additional_workflows"] = json!({"next":next});
    save(root, &doc)?;
    Ok(doc)
}

fn bias_id() -> nxrt_session::WeightId {
    nxrt_session::WeightId::from_digest(nxrt_loader::WeightStore::compute_content_digest(
        DataType::Float32,
        &[2],
        &[0.5f32, 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    ))
}

fn stages<'a>() -> [ManagedEntrypoint<'a>; 2] {
    [
        ManagedEntrypoint::default(),
        ManagedEntrypoint::new(Some("next")),
    ]
}

#[test]
fn component_resources_are_scoped_to_invoked_graphs_in_one_entry() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("group");
    with_consumer(&root)?;
    let grants = Arc::new(Mappings::default());
    let mut opts = options(grants.clone())?;
    let base = nxrt_session::SharedWeightGroup::new("base");
    let selected = nxrt_session::SharedWeightGroup::new("selected");
    let writer = nxrt_session::SharedWeightGroup::new("writer");
    let next = opts.resources.clone().weight_sharing_group(&selected);
    let component = opts.resources.clone().weight_sharing_group(&writer);
    opts.resources = opts.resources.weight_sharing_group(&base);
    let mut entries = stages();
    entries[1].resources = Some(&next);
    // "sum" exists in the package, but only the first workflow invokes it.
    entries[1].components.insert("sum", &component);
    let err = ManagedWorkflow::open_package_group(&root, &entries, options(grants.clone())?)
        .err()
        .expect("unused component");
    assert!(format!("{err:#}").contains("sum"), "{err:#}");
    assert_eq!(grants.0.load(Ordering::Relaxed), 0);

    entries[1].components.clear();
    entries[1].components.insert("populate", &component);
    let programs = ManagedWorkflow::open_package_group(&root, &entries, opts)?;
    assert_eq!(grants.0.load(Ordering::Relaxed), 1);
    let bias = bias_id();
    assert_eq!(base.weight_record(bias).unwrap().ref_count, 2);
    assert_eq!(selected.weight_record(bias).unwrap().ref_count, 1);
    assert_eq!(writer.weight_record(bias).unwrap().ref_count, 1);
    drop(programs);
    for group in [&base, &selected, &writer] {
        assert_eq!(group.stats().active_sessions, 0);
        assert_eq!(group.stats().unique_weights, 0);
    }
    assert_eq!(Arc::strong_count(&grants.1), 1);
    Ok(())
}

#[test]
fn package_group_shares_mappings_but_transfers_history_only_on_install() -> anyhow::Result<()> {
    for zip in [false, true] {
        let temp = tempfile::tempdir()?;
        let original = tempfile::tempdir()?;
        let root = original.path().join("stages");
        with_consumer(&root)?;
        let path = if zip {
            let archive = temp.path().join("stages.nxrtpackage");
            pack(&root, &archive)?;
            original.close()?;
            archive
        } else {
            root
        };
        let grants = Arc::new(Mappings::default());
        let mut opts = options(grants.clone())?;
        let group = nxrt_session::SharedWeightGroup::new("package");
        opts.resources = opts.resources.weight_sharing_group(&group);
        let pages = pool(32)?;
        opts.owners.insert(
            "left".into(),
            KvOwner::with_store(16.try_into()?, Arc::new(pages.clone())).into(),
        );
        let [mut producer, mut consumer]: [_; 2] =
            ManagedWorkflow::open_package_group(&path, &stages(), opts)?
                .try_into()
                .ok()
                .expect("two requested programs");
        assert_eq!(grants.0.load(Ordering::Relaxed), 1);
        // Both ordinary sum graphs and both opaque writers reference bias.bin.
        let bias = bias_id();
        assert_eq!(group.weight_record(bias).unwrap().ref_count, 4);
        let mut state = producer.start(&[])?;
        producer.run_tensors(&mut state, inputs(1.)?)?;
        let mut branch = producer.fork(&state)?;
        assert!(consumer.start(&[]).is_err());
        assert!(consumer.run_tensors(&mut state, inputs(2.)?).is_err());
        let plan = consumer.plan_handoff(&mut state)?;
        assert_eq!(plan.host_copy_bytes(), 0);
        plan.install()?;
        let expected = producer.run_tensors(&mut branch, inputs(2.)?)?;
        assert_eq!(state.export_bytes("left")?, 32);
        drop(producer);
        assert_eq!(group.weight_record(bias).unwrap().ref_count, 2);
        let actual = consumer.run_tensors(&mut state, inputs(2.)?)?;
        assert_eq!(
            actual["average"].to_vec_f32()?,
            expected["average"].to_vec_f32()?
        );
        for slot in ["left", "right"] {
            assert_eq!(
                state.export_kv(slot)?[1].to_vec_f32(),
                [5., 7., 6.5, 9., 9., 12., 11.5, 15.]
            );
        }
        drop((consumer, state, branch, expected, actual));
        assert_eq!(group.stats().active_sessions, 0);
        assert_eq!(group.stats().unique_weights, 0);
        assert_eq!(pages.live_page_counts()?, (0, 0));
        assert_eq!(Arc::strong_count(&grants.1), 1);
    }
    Ok(())
}

fn split_history_groups(groups: &mut serde_json::Value) {
    groups["peer"] = groups["history"].clone();
    for (group, remove) in [("history", "right"), ("peer", "left")] {
        groups[group]["binding"]["slots"]
            .as_object_mut()
            .unwrap()
            .remove(remove);
    }
}

#[test]
fn live_storage_deduplicates_aliases_across_opaque_groups() -> anyhow::Result<()> {
    use nxrt_engine::managed::{
        ManagedWorkflowState,
        SlotScope::{All, Group, Slot},
    };
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("split");
    let mut doc = write_package(&root)?;
    let groups = &mut doc["pipeline"]["workflow"]["slot_groups"];
    for name in ["left", "right"] {
        groups["history"]["binding"]["slots"][name]["initializer"] = json!("required");
    }
    split_history_groups(groups);
    save(&root, &doc)?;
    let mut opts = options(Default::default())?;
    let owner = KvOwner::with_store(16.try_into()?, Arc::new(pool(8)?));
    for name in ["left", "right"] {
        opts.owners.insert(name.into(), owner.clone().into());
    }
    let mut program = ManagedWorkflow::open_package(&root, None, opts)?;
    let seed = program.initial_kv(
        "left",
        [
            Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?,
            Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?,
        ],
    )?;
    let mut state = program.start(&[("left", seed.clone()), ("right", seed)])?;
    let single = ManagedWorkflowState::slot_storage(&[&state], Slot("left"))?;
    assert_eq!(
        single,
        ManagedWorkflowState::slot_storage(&[&state], Group("history"))?
    );
    assert_eq!(
        single,
        ManagedWorkflowState::slot_storage(&[&state], Group("peer"))?
    );
    assert_eq!(
        (
            single.logical_bytes,
            single.unique_bytes,
            single.shared_bytes
        ),
        (16, 32, 0)
    );
    let both = ManagedWorkflowState::slot_storage(&[&state], All)?;
    assert_eq!((both.logical_bytes, both.referenced_bytes), (32, 64));
    assert_eq!(
        (both.unique_bytes, both.shared_bytes, both.saved_bytes()),
        (32, 32, 32)
    );
    // The first writer fills the partial page. Only the second must detach.
    program.run_tensors(&mut state, inputs(1.)?)?;
    let after = ManagedWorkflowState::slot_storage(&[&state], All)?;
    assert_eq!((after.logical_bytes, after.unique_bytes), (96, 128));
    assert_eq!(after.shared_units, 0);
    assert_eq!((after.cow_units, after.cow_bytes), (1, 32));
    let left = ManagedWorkflowState::slot_storage(&[&state], Group("history"))?;
    let right = ManagedWorkflowState::slot_storage(&[&state], Group("peer"))?;
    assert_eq!(left.cow_units + right.cow_units, 1);
    assert_eq!(left.cow_bytes + right.cow_bytes, 32);
    let fork = program.fork(&state)?;
    let union = ManagedWorkflowState::slot_storage(&[&state, &fork], All)?;
    assert_eq!((union.cow_units, union.cow_bytes), (1, 32));
    assert_eq!(state.turn(), 1);
    Ok(())
}

#[test]
fn migration_charges_foreign_slots_and_carries_before_reading_pages() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("stages");
    let mut doc = with_consumer(&root)?;
    // The consumer combines the two source groups. Attribute copies to
    // the original owners even though their group names change.
    let groups = &mut doc["pipeline"]["workflow"]["slot_groups"];
    split_history_groups(groups);
    save(&root, &doc)?;
    let shared = KvOwner::dense(16.try_into()?);
    let counts = Arc::new(StoreCounts::default());
    let pages = pool(8)?;
    let receiving = HostTensorAllocator::new(Arc::new(CpuExecutionProvider::new()?))?;
    let open = |entry: Option<&str>, left: KvOwner, right: KvOwner| -> anyhow::Result<_> {
        let mut opts = options(Arc::default())?;
        if entry.is_some() {
            opts.allocator = receiving.clone();
        }
        opts.owners.insert("left".into(), left.into());
        opts.owners.insert("right".into(), right.into());
        ManagedWorkflow::open_package(&root, entry, opts)
    };
    let mut producer = open(
        None,
        KvOwner::with_store(16.try_into()?, counts.observe(pages.clone())),
        shared.clone(),
    )?;
    let mut state = producer.start(&[])?;
    producer.run_tensors(&mut state, inputs(1.)?)?;
    let mut sibling = producer.fork(&state)?;
    let mut consumer = open(Some("next"), KvOwner::dense(16.try_into()?), shared)?;
    let before = counts.exported_bytes();
    // The left store has no backing hook. Observing the peer group must
    // neither query the left store nor hide its absence in a full report.
    use nxrt_engine::managed::{ManagedWorkflowState, SlotScope};
    let branches = [&state, &sibling];
    let peer = ManagedWorkflowState::slot_storage(&branches, SlotScope::Group("peer"))?;
    assert_eq!((peer.logical_bytes, peer.shared_bytes), (64, 32));
    let err = ManagedWorkflowState::slot_storage(&branches, SlotScope::All).unwrap_err();
    assert!(format!("{err:#}").contains("record_storage"), "{err:#}");
    assert_eq!(counts.exported_bytes(), before);
    assert!(consumer.plan_handoff(&mut state).is_err());
    let err = consumer
        .plan_migration(&mut state, 39)
        .err()
        .expect("budget");
    assert!(
        format!("{err:#}").contains("40 Host payload bytes"),
        "{err:#}"
    );
    let too_small = open(
        Some("next"),
        KvOwner::dense(16.try_into()?),
        KvOwner::dense(1.try_into()?),
    )?;
    let err = too_small
        .plan_migration(&mut state, 72)
        .err()
        .expect("capacity");
    assert!(format!("{err:#}").contains("capacity 1"), "{err:#}");
    let plan = consumer.plan_migration(&mut state, 40)?;
    assert_eq!(plan.migrated_slots().collect::<Vec<_>>(), [("left", 32)]);
    assert_eq!(plan.host_copy_bytes(), 40);
    use nxrt_engine::managed::SlotGroupTransfer;
    assert_eq!(
        plan.slot_group_transfers()
            .collect::<anyhow::Result<Vec<_>>>()?,
        [
            (
                "history",
                SlotGroupTransfer {
                    migrated_slots: 1,
                    host_copy_bytes: 32,
                    ..Default::default()
                }
            ),
            (
                "peer",
                SlotGroupTransfer {
                    shared_slots: 1,
                    shared_bytes: 32,
                    ..Default::default()
                }
            ),
        ]
    );
    let groups = plan
        .slot_group_estimates()
        .collect::<anyhow::Result<Vec<_>>>()?;
    assert_eq!(groups.len(), 2);
    assert_eq!((groups[0].0, groups[0].1.kv_pairs), ("history", 1));
    assert_eq!(groups[0].1.host.retained_bytes, 32);
    assert_eq!(groups[1].0, "peer");
    assert_eq!(groups[1].1.transfer.shared_bytes, 32);
    assert_eq!(groups[1].1.host, HostTransferFootprint::default());
    assert_eq!(plan.host_footprint()?.retained_bytes, 40);
    drop(plan);
    assert_eq!(state.turn(), 1);
    assert_eq!(counts.exported_bytes(), before);
    consumer.plan_migration(&mut state, 40)?.install()?;
    assert_eq!(counts.exported_bytes() - before, 32);
    // A handoff also transfers responsibility for future caller exports,
    // even for the right slot that never changed its physical owner.
    for slot in ["left", "right"] {
        for tensor in state.export_kv(slot)? {
            assert!(Arc::ptr_eq(
                tensor.host_tensor_allocator()?.provider(),
                receiving.provider()
            ));
        }
    }
    assert!(!Arc::ptr_eq(
        sibling.export_kv("right")?[0]
            .host_tensor_allocator()?
            .provider(),
        receiving.provider()
    ));
    assert_eq!(state.turn(), 0);
    assert!(producer.run_tensors(&mut state, inputs(2.)?).is_err());
    let expected = producer.run_tensors(&mut sibling, inputs(2.)?)?;
    drop((sibling, producer));
    assert_eq!(pages.live_page_counts()?, (0, 0));
    let actual = consumer.run_tensors(&mut state, inputs(2.)?)?;
    assert_eq!(
        actual["average"].to_vec_f32()?,
        expected["average"].to_vec_f32()?
    );
    for slot in ["left", "right"] {
        assert_eq!(
            state.export_kv(slot)?[1].to_vec_f32(),
            [5., 7., 6.5, 9., 9., 12., 11.5, 15.]
        );
    }
    Ok(())
}

#[test]
fn migration_rechecks_scratch_between_serial_imports() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("stages");
    with_consumer(&root)?;
    let mut producer = ManagedWorkflow::open_package(&root, None, options(Arc::default())?)?;
    let mut state = producer.start(&[])?;
    producer.run_tensors(&mut state, inputs(1.)?)?;
    let mut control = producer.fork(&state)?;
    let store = Arc::new(ChangingStore {
        block_rows: 0.into(),
        extra_scratch_after_import: 32,
        ..ChangingStore::new(pool(8)?)
    });
    let mut opts = options(Arc::default())?;
    for name in ["left", "right"] {
        opts.owners.insert(
            name.into(),
            KvOwner::with_store(16.try_into()?, store.clone()).into(),
        );
    }
    let mut consumer = ManagedWorkflow::open_package(&root, Some("next"), opts)?;
    // Two 32-byte histories and an 8-byte tensor. Dense sources lend the pair.
    let plan = consumer.plan_migration(&mut state, 72)?;
    assert_eq!(plan.host_footprint()?.peak_bytes(), 72);
    let err = plan
        .with_host_peak_limit(71)
        .err()
        .expect("too little headroom");
    assert!(err.to_string().contains("72 peak Host bytes"), "{err:#}");
    assert_eq!(store.imports.load(Ordering::Relaxed), 0);

    let err = consumer
        .plan_migration(&mut state, 72)?
        .with_host_peak_limit(72)?
        .install()
        .unwrap_err();
    let reason = format!("{err:#}");
    assert!(
        reason.contains("slot \"right\"") && reason.contains("replan"),
        "{reason}"
    );
    assert_eq!(store.imports.load(Ordering::Relaxed), 1);
    assert_eq!(store.pool.live_page_counts()?, (0, 0));
    assert_eq!(state.turn(), 1);
    let expected = producer.run_tensors(&mut control, inputs(2.)?)?;
    consumer
        .plan_migration(&mut state, 72)?
        .with_host_peak_limit(104)?
        .install()?;
    let actual = consumer.run_tensors(&mut state, inputs(2.)?)?;
    assert_eq!(
        actual["average"].to_vec_f32()?,
        expected["average"].to_vec_f32()?
    );
    for id in ["left", "right"] {
        assert_eq!(
            state.export_kv(id)?[1].to_vec_f32(),
            control.export_kv(id)?[1].to_vec_f32()
        );
    }
    Ok(())
}

#[test]
fn failed_second_page_import_releases_the_first_and_preserves_the_source() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("stages");
    with_consumer(&root)?;
    let mut producer = ManagedWorkflow::open_package(&root, None, options(Arc::default())?)?;
    let mut state = producer.start(&[])?;
    producer.run_tensors(&mut state, inputs(1.)?)?;
    let mut sibling = producer.fork(&state)?;
    let open = |pages: &PagedKvStore| -> anyhow::Result<_> {
        let mut opts = options(Arc::default())?;
        for name in ["left", "right"] {
            opts.owners.insert(
                name.into(),
                KvOwner::with_store(16.try_into()?, Arc::new(pages.clone())).into(),
            );
        }
        ManagedWorkflow::open_package(&root, Some("next"), opts)
    };
    let small = one_page()?;
    let limited = open(&small)?;
    let err = limited
        .plan_migration(&mut state, 72)?
        .install()
        .unwrap_err();
    assert!(format!("{err:#}").contains("slot \"right\""), "{err:#}");
    assert_eq!(small.live_page_counts()?, (0, 0));
    assert_eq!(state.turn(), 1);
    let expected = producer.run_tensors(&mut state, inputs(2.)?)?;
    let pages = pool(8)?;
    let mut consumer = open(&pages)?;
    consumer.plan_migration(&mut sibling, 72)?.install()?;
    assert_eq!(pages.live_page_counts()?, (2, 0));
    let actual = consumer.run_tensors(&mut sibling, inputs(2.)?)?;
    assert_eq!(
        actual["average"].to_vec_f32()?,
        expected["average"].to_vec_f32()?
    );
    for slot in ["left", "right"] {
        assert_eq!(
            state.export_kv(slot)?[1].to_vec_f32(),
            sibling.export_kv(slot)?[1].to_vec_f32()
        );
    }
    drop(sibling);
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn package_group_releases_all_mappings_if_later_binding_fails() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("group");
    let doc = with_consumer(&root)?;
    let grants = Arc::new(Mappings::default());
    let group = nxrt_session::SharedWeightGroup::new("rollback");
    let load = |keys: &[ManagedEntrypoint<'_>]| {
        let mut opts = options(grants.clone())?;
        opts.resources = opts.resources.weight_sharing_group(&group);
        ManagedWorkflow::open_package_group(&root, keys, opts)
    };
    assert!(load(&[]).is_err());
    assert!(
        load(&[
            ManagedEntrypoint::default(),
            ManagedEntrypoint::new(Some("missing"))
        ])
        .is_err()
    );
    let mut limited = options(grants.clone())?;
    limited.limits.inline_tensor_bytes = 15.try_into()?;
    let error = ManagedWorkflow::open_package_group(&root, &stages(), limited)
        .err()
        .expect("two writable eight-byte inputs");
    assert!(
        format!("{error:#}").contains("inline_tensor_bytes"),
        "{error:#}"
    );
    assert_eq!(grants.0.load(Ordering::Relaxed), 0);
    let mut incompatible = doc.clone();
    let next = &mut incompatible["pipeline"]["additional_workflows"]["next"];
    next["slot_groups"]["history"]["binding"]["slots"]["left"]["value_type"]["name"] =
        json!("TensorBundle");
    save(&root, &incompatible)?;
    let err = load(&stages()).err().expect("conflicting owners");
    assert!(format!("{err:#}").contains("conflicting types"), "{err:#}");
    assert_eq!(grants.0.load(Ordering::Relaxed), 0);
    save(&root, &doc)?;
    let denied = options(grants.clone())?
        .resources
        .ep_context_resolver(|_, _| Err("untrusted target".into()));
    let mut entries = stages();
    entries[1].components.insert("next_sum", &denied);
    let err = load(&entries).err().expect("resolver failure");
    let text = format!("{err:#}");
    assert!(
        text.contains("next_sum") && text.contains("untrusted target"),
        "{text}"
    );
    assert_eq!(group.stats().active_sessions, 0);
    assert_eq!(group.stats().unique_weights, 0);
    assert_eq!(grants.0.load(Ordering::Relaxed), 1);
    assert_eq!(Arc::strong_count(&grants.1), 1);
    fs::write(root.join("next.onnx"), [0xff])?;
    let err = load(&stages()).err().expect("corrupt second program");
    assert!(format!("{err:#}").contains("next.onnx"), "{err:#}");
    assert_eq!(grants.0.load(Ordering::Relaxed), 2);
    assert_eq!(Arc::strong_count(&grants.1), 1);
    assert!(group.stats().total_registrations > 0);
    assert_eq!(group.stats().active_sessions, 0);
    assert_eq!(group.stats().unique_weights, 0);
    let programs = load(&stages()[..1])?;
    assert_eq!(programs.len(), 1);
    Ok(())
}

#[test]
fn package_graphs_keep_only_their_own_mappings() -> anyhow::Result<()> {
    for zip in [false, true] {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("source");
        write_package(&root)?;
        let path = if zip {
            let path = temp.path().join("group.nxrtpackage");
            pack(&root, &path)?;
            path
        } else {
            root
        };
        let limits = Default::default();
        let (assets, pinned) =
            nxrt_model_io::PipelineAssets::load_entrypoint(&path, None, &limits)?;
        let graphs = &assets.directory.model_paths;
        let grants = Arc::new(Mappings::default());
        let mut loader = nxrt_loader::PackageGraphs::new(pinned.graph_root(), Some(grants.clone()));
        let (_, writer) = loader.source(&graphs["populate"], &[], &limits)?;
        let (_, reader) = loader.source(&graphs["inspect"], &[], &limits)?;
        drop(loader);
        assert_eq!(writer.mapped_external_bytes(), 8);
        assert_eq!(reader.mapped_external_bytes(), 0);
        assert_eq!(Arc::strong_count(&grants.1), 2);
        drop(writer);
        assert_eq!(Arc::strong_count(&grants.1), 1);
        drop(reader);
    }
    Ok(())
}

#[test]
fn moved_package_matches_explicit_calls_and_shares_external_weights() -> anyhow::Result<()> {
    for zipped in [false, true] {
        compare_packaged_calls(zipped, Fixture::ExternalLiteral)?;
        compare_packaged_calls(zipped, Fixture::ExternalAsset)?;
        compare_packaged_calls(zipped, Fixture::Assembled)?;
    }
    Ok(())
}

enum Fixture {
    ExternalLiteral,
    ExternalAsset,
    Assembled,
}

fn declare_seed(doc: &mut serde_json::Value) -> Vec<u8> {
    let seed = &mut doc["pipeline"]["workflow"]["inputs"]["seed"];
    seed["source"] = json!({"kind":"artifact","path":"initial.f32"});
    seed["required"] = json!(true);
    seed.as_object_mut().unwrap().remove("default");
    [3f32, 4.].into_iter().flat_map(f32::to_le_bytes).collect()
}

fn artifact_seed(root: &Path, doc: &mut serde_json::Value) -> anyhow::Result<()> {
    fs::write(root.join("initial.f32"), declare_seed(doc))?;
    save(root, doc)
}

fn assemble_accumulator(
    root: &Path,
    edit: impl FnOnce(&mut serde_json::Value),
) -> anyhow::Result<()> {
    let mut doc = json!({"schema_version":"v2","pipeline":{"workflow":workflow()?}});
    for (id, component) in doc["pipeline"]["workflow"]["components"]
        .as_object_mut()
        .unwrap()
    {
        component["implementation"] = json!({"kind":"onnx","artifact":format!("{id}.onnx")});
    }
    let seed = declare_seed(&mut doc);
    edit(&mut doc);
    workflow_package::publish(
        root,
        doc,
        vec![
            ("sum", sum_graph()?),
            ("populate", pair_graph()?),
            ("inspect", reader_graph()?),
        ],
        vec![("initial.f32", seed)],
    )?;
    Ok(())
}

#[test]
fn assembly_rejects_wrong_slot_program_before_publication() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("bad");
    for (case, expected) in [
        ("missing", "without a slot"),
        ("wrong_type", "expects pkg.nxrt.state::WindowState"),
        ("read_only", "select an explicit successor"),
        ("unknown", "requires opaque port"),
        ("crossed", "descended from input"),
        ("additional", "descended from input"),
        ("template", "package.prompt_template"),
    ] {
        let error = assemble_accumulator(&root, |doc| {
            if case == "template" {
                doc["package"] = json!({"prompt_template":"missing.jinja"});
                return;
            }
            let mut program = &mut doc["pipeline"]["workflow"];
            if case == "additional" {
                let mut other = program.clone();
                other.as_object_mut().unwrap().remove("components");
                doc["pipeline"]["additional_workflows"] = json!({"other":other});
                program = &mut doc["pipeline"]["additional_workflows"]["other"];
            }
            let slots = &mut program["slot_groups"]["history"]["binding"]["slots"];
            match case {
                "missing" => {
                    slots.as_object_mut().unwrap().remove("right");
                }
                "wrong_type" => slots["left"]["value_type"]["name"] = json!("WindowState"),
                "read_only" => slots["left"]["bindings"]["populate"]["successor"] = json!(null),
                "unknown" => slots["left"]["bindings"]["inspect"]["input"] = json!("unknown"),
                _ => {
                    slots["left"]["bindings"]["populate"]["successor"] = json!("b_out");
                    slots["right"]["bindings"]["populate"]["successor"] = json!("a_out");
                }
            }
        })
        .unwrap_err();
        assert!(format!("{error:#}").contains(expected), "{case}: {error:#}");
        assert!(!root.exists());
    }
    Ok(())
}

fn compare_packaged_calls(zip: bool, fixture: Fixture) -> anyhow::Result<()> {
    let source = tempfile::tempdir()?;
    let clean = tempfile::tempdir()?;
    let root = clean.path().join("moved");
    let original = source.path().join("original");
    let external = !matches!(fixture, Fixture::Assembled);
    let artifact = !matches!(fixture, Fixture::ExternalLiteral);
    if external {
        let mut doc = write_package(&original)?;
        if artifact {
            artifact_seed(&original, &mut doc)?;
        }
    } else {
        assemble_accumulator(&original, |_| {})?;
    }
    let root = if zip {
        let target = root.with_extension("nxrtpackage");
        pack(&original, &target)?;
        target
    } else {
        fs::rename(&original, &root)?;
        root
    };
    source.close()?;
    let grants = Arc::new(Mappings::default());
    let mut opts = options(grants.clone())?;
    let pool = pool(32)?;
    opts.owners.insert(
        "left".into(),
        KvOwner::with_store(16.try_into()?, Arc::new(pool.clone())).into(),
    );
    let mut program = ManagedWorkflow::open_package(&root, None, opts)?;
    assert_eq!(grants.0.load(Ordering::Relaxed), usize::from(external));
    let mut state = program.start(&[])?;
    if artifact {
        if !zip {
            fs::remove_file(root.join("initial.f32"))?;
        }
        let err = program
            .run_tensors(&mut state, request(1.)?.inputs)
            .err()
            .expect("package owns the seed");
        assert!(
            format!("{err:#}").contains("externally_suppliable"),
            "{err:#}"
        );
        assert_eq!(state.turn(), 0);
    }

    let owner = KvOwner::dense(16.try_into()?);
    // The explicit reference has no dependency on a packaged file or mapping.
    let mut writer = pair(&owner)?;
    let mut reader = reader_session(owner)?;
    let mut a = writer.empty("a")?;
    let mut b = writer.empty("b")?;
    let query = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let mut acc = [3., 4.];
    let [dx, dy] = if external { [0.5, 1.] } else { [0., 0.] };
    for delta in [1., 2., -1.] {
        for _ in 0..2 {
            acc[0] += delta + dx;
            acc[1] += delta + dy;
            let x = Tensor::from_f32(&[1, 1, 1, 2], &[acc[0] + dx, acc[1] + dy])?;
            let out = writer.invoke(&[("x", &x)], &[("a", &a), ("b", &b)])?;
            a = out.state("a_out")?.clone();
            b = out.state("b_out")?.clone();
        }
        let reference = reader.invoke(&[("query", &query)], &[("bank", &a)])?;
        let actual = program.run_tensors(&mut state, inputs(delta)?)?;
        assert_eq!(
            actual["average"].to_vec_f32()?,
            reference.tensor("result")?.to_vec_f32()
        );
        for (id, value) in [("left", &a), ("right", &b)] {
            for (actual, expected) in state.export_kv(id)?.iter().zip(value.export()?) {
                assert_eq!(actual.shape, expected.shape);
                assert_eq!(actual.to_vec_f32(), expected.to_vec_f32());
            }
        }
    }
    assert_eq!(state.turn(), 3);
    let mut fresh = program.start(&[])?;
    program.run_tensors(&mut fresh, inputs(1.)?)?;
    assert_eq!(
        fresh.export_kv("right")?[1].to_vec_f32(),
        if external {
            [5., 7., 6.5, 9.]
        } else {
            [4., 5., 5., 6.]
        }
    );
    drop(fresh);
    assert_eq!(fs::read_dir(clean.path())?.count(), 1);
    drop(state);
    assert_eq!(pool.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn prepared_aliases_preserve_package_seed_authority() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("loop");
    let mut doc = write_package(&root)?;
    let input = &mut doc["pipeline"]["workflow"]["inputs"]["increment"];
    input["source"]["name"] = json!("delta");
    let row = |x| Value::from_slice_f32(&[x; 2], &[1, 1, 1, 2]);
    for allowed in [false, true] {
        doc["pipeline"]["workflow"]["inputs"]["seed"]["externally_suppliable"] = json!(allowed);
        artifact_seed(&root, &mut doc)?;
        let mut engine = nxrt_engine::Engine::from_workflow_package(
            &root,
            None,
            &Default::default(),
            2.try_into()?,
            None,
        )?;
        let mut call = request(1.)?;
        call.inputs.remove("seed");
        call.inputs.remove("increment");
        let mut plan = engine.prepare_pipeline(call.with_input("delta", row(1.)?))?;
        assert_eq!(
            plan.execute()?["average"].to_vec_f32()?,
            [5.75, 8., 5.75, 8.]
        );
        plan.set_input("delta", row(3.)?)?;
        assert_eq!(
            plan.execute()?["average"].to_vec_f32()?,
            [8.75, 11., 8.75, 11.]
        );
        let update = plan.set_input("seed", row(0.)?);
        let expected = if allowed {
            update?;
            [5.75, 7., 5.75, 7.]
        } else {
            assert!(
                update
                    .unwrap_err()
                    .to_string()
                    .contains("externally_suppliable")
            );
            [8.75, 11., 8.75, 11.]
        };
        assert!(plan.set_input("missing", row(0.)?).is_err());
        assert_eq!(plan.execute()?["average"].to_vec_f32()?, expected);
        plan.set_input("increment", row(1.)?)?;
        let expected = if allowed {
            [2.75, 4., 2.75, 4.]
        } else {
            [5.75, 8., 5.75, 8.]
        };
        assert_eq!(plan.execute()?["average"].to_vec_f32()?, expected);
    }
    Ok(())
}

#[test]
fn supplied_artifact_seed_is_private_to_the_authorized_turn() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("model");
    let mut doc = write_package(&root)?;
    doc["pipeline"]["workflow"]["inputs"]["seed"]["externally_suppliable"] = json!(true);
    artifact_seed(&root, &mut doc)?;
    let mut program = ManagedWorkflow::open_package(&root, None, options(Default::default())?)?;
    let mut first = program.start(&[])?;
    program.run_tensors(&mut first, request(1.)?.inputs)?;
    assert_eq!(first.export_kv("left")?[1].to_vec_f32(), [2., 3., 3.5, 5.]);
    let mut second = program.start(&[])?;
    program.run_tensors(&mut second, inputs(1.)?)?;
    assert_eq!(second.export_kv("left")?[1].to_vec_f32(), [5., 7., 6.5, 9.]);
    Ok(())
}

#[test]
fn artifact_inputs_are_bounded_and_never_resolved_from_neighbors() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("model");
    let mut doc = write_package(&root)?;
    artifact_seed(&root, &mut doc)?;
    let opts = || options(Default::default());
    let mut limited = opts()?;
    limited.limits.inline_tensor_bytes = 7.try_into()?;
    refuses(&root, None, limited, "inline_tensor_bytes");
    let member = root.join("initial.f32");
    fs::rename(&member, temp.path().join("initial.f32"))?;
    let file = temp.path().join("closed.nxrtpackage");
    pack(&root, &file)?;
    refuses(&file, None, opts()?, "initial.f32");
    for size in [7, 9] {
        fs::write(&member, vec![0; size])?;
        refuses(&root, None, opts()?, "exactly 8 bytes");
    }
    let seed = &mut doc["pipeline"]["workflow"]["inputs"]["seed"];
    seed["source"]["path"] = json!("../initial.f32");
    save(&root, &doc)?;
    refuses(&root, None, opts()?, "package-relative");
    Ok(())
}

#[test]
fn required_initial_history_is_checked_before_the_first_turn() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    let mut doc = write_package(&root)?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"]["left"]["initializer"] =
        json!("required");
    save(&root, &doc)?;
    let package =
        nxrt_engine::managed::PreparedWorkflowPackage::discover(&root, None, &Default::default())?
            .unwrap();
    package.check_explicit_workflow()?;
    let err = package.check_text_generation().unwrap_err();
    assert!(
        err.to_string()
            .contains("slot left requires external initialization"),
        "{err:#}"
    );
    let mut program = ManagedWorkflow::open_package(&root, None, options(Default::default())?)?;
    assert!(program.start(&[]).is_err());
    let pair = || -> anyhow::Result<_> {
        Ok([
            Tensor::from_f32(&[1, 1, 1, 2], &[1., 2.])?,
            Tensor::from_f32(&[1, 1, 1, 2], &[3., 4.])?,
        ])
    };
    assert!(program.empty_kv("right", 1.try_into()?).is_err());
    assert!(program.empty_kv("left", 2.try_into()?).is_err());
    let empty = program.empty_kv("left", 1.try_into()?)?;
    assert_eq!(empty.history()?.length, 0);
    assert!(program.initial_kv("right", pair()?).is_err());
    let mut invalid = pair()?;
    invalid[1] = Tensor::zeros(DataType::Float32, vec![1, 1, 1, 3])?;
    assert!(program.initial_kv("left", invalid).is_err());
    let value = program.initial_kv("left", pair()?)?;
    let mut state = program.start(&[("left", value)])?;
    assert_eq!(state.export_bytes("left")?, 16);
    assert_eq!(state.export_bytes("right")?, 0);
    assert_eq!(state.export_kv("left")?[1].to_vec_f32(), [3., 4.]);
    program.run_tensors(&mut state, inputs(1.)?)?;
    assert_eq!(state.export_bytes("left")?, 48);
    assert_eq!(state.export_bytes("right")?, 32);
    assert_eq!(
        state.export_kv("left")?[1].to_vec_f32(),
        [3., 4., 5., 7., 6.5, 9.]
    );
    assert_eq!(state.export_kv("right")?[1].to_vec_f32(), [5., 7., 6.5, 9.]);
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"]["left"]["initializer"] =
        json!("zero");
    save(&root, &doc)?;
    refuses(
        &root,
        None,
        options(Default::default())?,
        "fixed-shape TensorBundle",
    );
    Ok(())
}

fn refuses(root: &Path, entry: Option<&str>, opts: ManagedLoadOptions, expected: &str) {
    let error = ManagedWorkflow::open_package(root, entry, opts)
        .err()
        .expect("package must fail");
    assert!(format!("{error:#}").contains(expected), "{error:#}");
}

#[test]
fn explicit_entrypoint_limits_and_bad_bindings_fail_closed() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    let mut doc = write_package(&root)?;
    let grants = Arc::new(Mappings::default());
    let opts = || options(grants.clone());
    refuses(&root, Some("missing"), opts()?, "missing");
    let mut limited = opts()?;
    limited.limits.text_bytes = 12.try_into()?;
    refuses(&root, None, limited, "text_bytes");
    let mut wrong = opts()?;
    wrong
        .owners
        .insert("unknown".into(), KvOwner::dense(8.try_into()?).into());
    refuses(&root, None, wrong, "unknown");
    assert_eq!(grants.0.load(Ordering::Relaxed), 0);
    let mut selected = doc["pipeline"]["workflow"].clone();
    selected.as_object_mut().unwrap().remove("components");
    doc["pipeline"]["additional_workflows"] = json!({"other":selected});
    save(&root, &doc)?;
    let _ = ManagedWorkflow::open_package(&root, Some("other"), opts()?)?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"]["left"]["bindings"]
        ["inspect"]["input"] = json!("missing_bank");
    save(&root, &doc)?;
    refuses(&root, None, opts()?, "missing_bank");
    fs::remove_file(root.join("inspect.onnx"))?;
    refuses(&root, None, opts()?, "inspect.onnx");
    Ok(())
}

#[cfg(unix)]
#[test]
fn linked_members_cannot_escape_before_mapping() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    write_package(&root)?;
    let grants = Arc::new(Mappings::default());
    for member in ["inference_metadata.json", "populate.onnx", "bias.bin"] {
        let inside = root.join(member);
        let outside = temp.path().join(member);
        fs::rename(&inside, &outside)?;
        std::os::unix::fs::symlink(&outside, &inside)?;
        refuses(
            &root,
            None,
            options(grants.clone())?,
            "escapes package root",
        );
        assert_eq!(grants.0.load(Ordering::Relaxed), 0);
        fs::remove_file(&inside)?;
        fs::rename(outside, inside)?;
    }
    Ok(())
}

#[test]
fn bias_broadcast_must_not_expand_time_even_with_a_forged_output_shape() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    write_package(&root)?;
    let path = root.join("populate.onnx");
    let mut model = nxrt_loader::proto::onnx::ModelProto::decode(fs::read(&path)?.as_slice())?;
    let graph = model.graph.as_mut().unwrap();
    let bias = graph
        .initializer
        .iter_mut()
        .find(|t| t.name == "offset")
        .unwrap();
    // Same file length, but broadcasting [2,1] would turn one row into two.
    bias.dims = vec![2, 1];
    fs::write(path, model.encode_to_vec())?;
    refuses(&root, None, options(Default::default())?, "axis-preserving");
    Ok(())
}

#[test]
fn selected_graphs_only_and_declared_tensor_contracts_are_checked() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("package");
    let mut doc = write_package(&root)?;
    let mut other = doc["pipeline"]["workflow"].clone();
    other.as_object_mut().unwrap().remove("components");
    other["steps"][0]["steps"][0]["component"] = json!("alternate_sum");
    doc["pipeline"]["additional_workflows"] = json!({"alternate":other});
    let components = &mut doc["pipeline"]["workflow"]["components"];
    components["alternate_sum"] = components["sum"].clone();
    components["alternate_sum"]["implementation"]["artifact"] = json!("absent.onnx");
    save(&root, &doc)?;
    let inspect = |key| {
        nxrt_engine::managed::PreparedWorkflowPackage::discover(&root, key, &Default::default())
    };
    let package = inspect(None)?.unwrap();
    package.check_explicit_workflow()?;
    let err = package.check_text_generation().unwrap_err();
    assert!(err.to_string().contains("role: tokens"), "{err:#}");
    let missing = inspect(Some("alternate")).err().unwrap();
    assert!(format!("{missing:#}").contains("absent.onnx"));
    let _ = ManagedWorkflow::open_package(&root, None, options(Default::default())?)?;
    refuses(
        &root,
        Some("alternate"),
        options(Default::default())?,
        "absent.onnx",
    );
    let ports = &mut doc["pipeline"]["workflow"]["components"]["inspect"]["ports"];
    *ports = json!({"inputs":{"query":{"dtype":"float32","shape":[1,2,3,2]}},"outputs":{"result":{"dtype":"float32","shape":[1,2,1,2]}}});
    save(&root, &doc)?;
    refuses(&root, None, options(Default::default())?, "axis 2");
    Ok(())
}

#[test]
fn corrupt_zip_weights_are_rejected_before_first_dispatch() -> anyhow::Result<()> {
    for member in ["bias.bin", "initial.f32"] {
        reject_corrupt_member(member)?;
    }
    Ok(())
}

fn reject_corrupt_member(member: &str) -> anyhow::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("original");
    let mut doc = write_package(&root)?;
    artifact_seed(&root, &mut doc)?;
    let path = temp.path().join("fixture.nxrtpackage");
    pack(&root, &path)?;
    let offset = {
        let package = onnx_model_package::archive::PackageArchive::open(
            fs::File::open(&path)?,
            Default::default(),
        )?;
        package.stored_range_unverified(member, 0..1)?.start
    };
    let mut file = fs::OpenOptions::new().write(true).open(&path)?;
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(&[0xff])?;
    drop(file);
    refuses(&path, None, options(Default::default())?, member);
    Ok(())
}

#[test]
fn zip_weight_window_cannot_read_into_the_next_member() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    write_package(&root)?;
    let path = root.join("populate.onnx");
    let mut model = nxrt_loader::proto::onnx::ModelProto::decode(fs::read(&path)?.as_slice())?;
    let bias = model
        .graph
        .as_mut()
        .unwrap()
        .initializer
        .iter_mut()
        .find(|t| t.name == "offset")
        .unwrap();
    bias.external_data.push(StringStringEntryProto {
        key: "offset".into(),
        value: "4".into(),
    });
    fs::write(&path, model.encode_to_vec())?;
    let package = temp.path().join("bad-window.nxrtpackage");
    pack(&root, &package)?;
    refuses(&package, None, options(Default::default())?, "exceeds file");
    Ok(())
}

#[test]
fn zip_cannot_fall_back_to_adjacent_files() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    write_package(&root)?;
    fs::rename(root.join("bias.bin"), temp.path().join("bias.bin"))?;
    let path = temp.path().join("incomplete.nxrtpackage");
    pack(&root, &path)?;
    let grants = Arc::new(Mappings::default());
    refuses(&path, None, options(grants.clone())?, "bias.bin");
    assert_eq!(grants.0.load(Ordering::Relaxed), 0);
    Ok(())
}

fn stage_artifact(
    root: &Path,
    component: &str,
    model: &str,
    format: &str,
) -> anyhow::Result<onnx_model_package::PreparedTarget> {
    use nxrt_loader::{PackageGraphs, PackageRoot};
    let root = root.canonicalize()?;
    let mut graphs = PackageGraphs::new(PackageRoot::Directory(root.as_path().into()), None);
    let (graph, weights) = graphs.executable(&root.join(model), &[], &Default::default())?;
    let stage = nxrt_session::compute_stage_fingerprint(&graph, &weights)?;
    write_stage_target(&root, component, model, format, "two", stage)
}

fn write_stage_target(
    root: &Path,
    component: &str,
    model: &str,
    format: &str,
    shape: &str,
    stage: nxrt_session::StageFingerprint,
) -> anyhow::Result<onnx_model_package::PreparedTarget> {
    use onnx_model_package::{PreparedProfile, PreparedTarget};
    let target = PreparedTarget {
        graph: stage.graph,
        weights: stage.weights,
        profile: PreparedProfile {
            semantics: format!("{component}-v1"),
            provider_abi: "cpu-v1".into(),
            compiler_abi: "test-v1".into(),
            runtime_abi: "tensor-v1".into(),
            device: "cpu".into(),
            precision: "fp32".into(),
            shape: shape.into(),
            capacity: "fixed".into(),
            options: format.into(),
        },
    };
    fs::write(root.join("sum.plan"), b"plan")?;
    fs::write(
        root.join("manifest.json"),
        serde_json::to_vec(&json!({
            "schema_version":"1.0", "components":{(component):{"component_name":component,"variants":{
                "cpu":{"variant_directory":".","executor_info":{"nxrt":{
                    "model_file":model, "prepared_v1":[{"target":target,"file":"sum.plan"}]
                }}}
            }}}
        }))?,
    )?;
    Ok(target)
}

#[test]
fn ordered_profiles_select_one_verified_stage_without_downgrade() -> anyhow::Result<()> {
    use nxrt_engine::{StagePreparation, managed::ManagedPreparation};
    use onnx_model_package::{PreparedTarget, SelectionRequest};
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    with_consumer(&root)?;
    let first = stage_artifact(&root, "sum", "sum.onnx", "first")?;
    let mut second = first.clone();
    second.profile.options = "second".into();
    let mut stale = first.clone();
    stale.weights = "old-weights".into();
    stale.profile.options = "stale".into();
    let mut foreign = first.clone();
    foreign.graph = "other-graph".into();
    let manifest = root.join("manifest.json");
    let mut data: serde_json::Value = serde_json::from_slice(&fs::read(&manifest)?)?;
    data["components"]["sum"]["variants"]["cpu"]["executor_info"]["nxrt"]["prepared_v1"] = json!([
        {"target": second, "file": "second.plan"},
        {"target": stale, "file": "absent.plan"},
        {"target": foreign, "file": "absent.plan"},
        {"target": first, "file": "sum.plan"}
    ]);
    fs::write(&manifest, serde_json::to_vec(&data)?)?;
    fs::write(root.join("second.plan"), b"next")?;
    let zip = temp.path().join("ordered.nxrtpackage");
    pack(&root, &zip)?;
    for path in [&root, &zip] {
        let run = |stages| -> anyhow::Result<()> {
            let mut entry = ManagedEntrypoint::default();
            entry.prepared.insert(
                "sum",
                ManagedPreparation {
                    selection: SelectionRequest::named("cpu"),
                    stages,
                },
            );
            let mut programs =
                ManagedWorkflow::open_package_group(path, &[entry], options(Arc::default())?)?;
            let mut state = programs[0].start(&[])?;
            programs[0].run_tensors(&mut state, inputs(1.)?)?;
            Ok(())
        };
        let installed = Arc::new(AtomicUsize::new(0));
        let file = |target: &PreparedTarget, bytes: &'static [u8], id| {
            let expected = target.clone();
            let chosen = installed.clone();
            StagePreparation::file(
                target.profile.clone(),
                4,
                temp.path().into(),
                move |actual, reader| {
                    assert_eq!(actual, &expected);
                    let mut data = Vec::new();
                    reader.read_to_end(&mut data)?;
                    assert_eq!(data, bytes);
                    Ok(())
                },
                move |_, _| {
                    assert_eq!(chosen.swap(id, Ordering::Relaxed), 0, "installed twice");
                    Ok(())
                },
            )
        };
        let a = file(&first, b"plan", 1);
        let b = file(&second, b"next", 2);
        let miss =
            StagePreparation::embedded(stale.profile.clone(), 4, |_, _| panic!("stale weights"));
        run(vec![miss.clone()])?;
        assert_eq!(installed.load(Ordering::Relaxed), 0);
        run(vec![a.clone(), b.clone()])?;
        assert_eq!(installed.swap(0, Ordering::Relaxed), 1);
        run(vec![miss, b.clone(), a.clone()])?;
        assert_eq!(installed.swap(0, Ordering::Relaxed), 2);
        let mut small = a.clone();
        small.byte_limit = 3;
        let denied =
            StagePreparation::embedded(first.profile.clone(), 4, |_, _| anyhow::bail!("denied"));
        for (policies, reason) in [
            (vec![], "empty prepared"),
            (vec![a.clone(), a], "duplicate prepared"),
            (vec![denied, b.clone()], "denied"),
            (vec![small, b], "limit"),
        ] {
            let err = run(policies).expect_err("must fail closed");
            assert!(format!("{err:#}").contains(reason), "{err:#}");
            assert_eq!(installed.load(Ordering::Relaxed), 0);
        }
    }
    Ok(())
}

#[test]
fn managed_files_authorize_before_install_and_retry_from_source() -> anyhow::Result<()> {
    use nxrt_engine::{StagePreparation, managed::ManagedPreparation};
    use std::io::Read;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    with_consumer(&root)?;
    let target = stage_artifact(&root, "sum", "sum.onnx", "cache-v1")?;
    let zip = temp.path().join("stages.nxrtpackage");
    pack(&root, &zip)?;
    for path in [&root, &zip] {
        let grants = Arc::new(Mappings::default());
        let cache = tempfile::tempdir()?;
        let directory = cache.path().join("private");
        let destination = directory.join("host.plan");
        let staged = destination.clone();
        let attempts = Arc::new(AtomicUsize::default());
        let installs = Arc::new(AtomicUsize::default());
        let (seen, installed) = (attempts.clone(), installs.clone());
        let expected = target.clone();
        let mut stage = StagePreparation::file(
            target.profile.clone(),
            4,
            directory.clone(),
            move |actual, reader| {
                assert_eq!(actual, &expected);
                match seen.fetch_add(1, Ordering::Relaxed) {
                    0 => anyhow::bail!("untrusted cache"),
                    1 => reader.read_exact(&mut [0; 2])?,
                    _ => {
                        let mut bytes = Vec::new();
                        reader.read_to_end(&mut bytes)?;
                        assert_eq!(bytes, b"plan");
                    }
                }
                Ok(())
            },
            move |_, mut file| {
                let mut bytes = Vec::new();
                file.read_to_end(&mut bytes)?;
                assert_eq!(bytes, b"plan", "installer requires a rewound handle");
                anyhow::ensure!(
                    installed.fetch_add(1, Ordering::Relaxed) != 0,
                    "cache offline"
                );
                file.persist_noclobber(&staged)?;
                Ok(())
            },
        );
        let load = |stage: &StagePreparation| {
            let mut entry = ManagedEntrypoint::default();
            entry.prepared.insert(
                "sum",
                ManagedPreparation {
                    selection: onnx_model_package::SelectionRequest::named("cpu"),
                    stages: vec![stage.clone()],
                },
            );
            ManagedWorkflow::open_package_group(path, &[entry], options(grants.clone())?)
        };
        // A profile miss never requires a writable cache directory.
        stage.profile.device = "foreign".into();
        drop(load(&stage)?);
        assert_eq!(attempts.load(Ordering::Relaxed), 0);
        stage.profile = target.profile.clone();
        let err = load(&stage).err().expect("missing private directory");
        assert!(format!("{err:#}").contains("private directory"), "{err:#}");
        fs::create_dir(&directory)?;
        for (cause, count) in [
            ("untrusted cache", 0),
            ("incomplete verification", 0),
            ("cache offline", 1),
        ] {
            let err = load(&stage)
                .err()
                .expect("cannot bypass a failed cache hit");
            assert!(format!("{err:#}").contains(cause), "{err:#}");
            assert_eq!(installs.load(Ordering::Relaxed), count);
            assert_eq!(fs::read_dir(&directory)?.count(), 0);
            assert_eq!(Arc::strong_count(&grants.1), 1);
        }
        let mut program = load(&stage)?.pop().unwrap();
        assert_eq!(fs::read(&destination)?, b"plan");
        assert_eq!(fs::read_dir(&directory)?.count(), 1);
        let mut state = program.start(&[])?;
        program.run_tensors(&mut state, inputs(1.)?)?;
        program.run_tensors(&mut state, inputs(2.)?)?;
        assert_eq!(
            state.export_kv("left")?[1].to_vec_f32(),
            [5., 7., 6.5, 9., 9., 12., 11.5, 15.]
        );
        assert_eq!(attempts.load(Ordering::Relaxed), 4);
        assert_eq!(installs.load(Ordering::Relaxed), 2);
    }
    Ok(())
}

#[test]
fn managed_immutable_file_checks_every_worker_and_preserves_conflicts() -> anyhow::Result<()> {
    use nxrt_engine::{StagePreparation, managed::ManagedPreparation};
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    with_consumer(&root)?;
    let target = stage_artifact(&root, "sum", "sum.onnx", "immutable-v1")?;
    let payload = vec![42u8; 16_385];
    fs::write(root.join("sum.plan"), &payload)?;
    let zip = temp.path().join("stages.nxrtpackage");
    pack(&root, &zip)?;
    let cache = tempfile::tempdir()?;
    let entry = cache.path().canonicalize()?.join("host.plan");
    let attempts = Arc::new(AtomicUsize::default());
    let seen = attempts.clone();
    let expected = target.clone();
    let trusted = payload.clone();
    let policy = StagePreparation::immutable_file(
        target.profile.clone(),
        payload.len() as u64,
        entry.clone(),
        move |actual, input| {
            assert_eq!(actual, &expected);
            let mut bytes = Vec::new();
            input.read_to_end(&mut bytes)?;
            anyhow::ensure!(bytes == trusted, "host denied payload");
            seen.fetch_add(1, Ordering::Relaxed);
            Ok(())
        },
    )?;
    let load = |path: &Path, stage: &StagePreparation| -> anyhow::Result<()> {
        let mut program = ManagedEntrypoint::default();
        program.prepared.insert(
            "sum",
            ManagedPreparation {
                selection: onnx_model_package::SelectionRequest::named("cpu"),
                stages: vec![stage.clone()],
            },
        );
        let mut programs = ManagedWorkflow::open_package_group(
            path,
            &[program],
            options(Arc::new(Mappings::default()))?,
        )?;
        let mut state = programs[0].start(&[])?;
        programs[0].run_tensors(&mut state, inputs(1.)?)?;
        Ok(())
    };
    // An incompatible profile leaves the destination untouched.
    let mut miss = policy.clone();
    miss.profile.device = "different".into();
    load(&root, &miss)?;
    assert_eq!(attempts.load(Ordering::Relaxed), 0);
    assert_eq!(fs::read_dir(cache.path())?.count(), 0);
    let start = std::sync::Barrier::new(2);
    let open = |path: &Path| {
        start.wait();
        load(path, &policy)
    };
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let worker = scope.spawn(|| open(&zip));
        open(&root)?;
        worker.join().unwrap()
    })?;
    assert_eq!(fs::read(&entry)?, payload);
    assert_eq!(fs::read_dir(cache.path())?.count(), 1);
    load(&zip, &policy)?;
    assert_eq!(attempts.load(Ordering::Relaxed), 3);
    // A local hit never bypasses independent authorization of a new package.
    let denied = StagePreparation::immutable_file(
        target.profile.clone(),
        payload.len() as u64,
        entry.clone(),
        |_, _| anyhow::bail!("receiver denied the new package"),
    )?;
    let err = load(&zip, &denied).unwrap_err();
    assert!(format!("{err:#}").contains("receiver denied"), "{err:#}");
    assert_eq!(fs::read(&entry)?, payload);
    // Keep the winner even on a same-length conflict in the final chunk.
    let mut different = payload.clone();
    *different.last_mut().unwrap() ^= 1;
    for conflict in [different, vec![42u8; 3]] {
        fs::write(&entry, &conflict)?;
        let err = load(&root, &policy).unwrap_err();
        let message = format!("{err:#}");
        assert!(
            message.contains("host.plan") && message.contains("existing cache"),
            "{message}"
        );
        assert_eq!(fs::read(&entry)?, conflict);
        assert_eq!(fs::read_dir(cache.path())?.count(), 1);
    }
    #[cfg(unix)]
    {
        fs::remove_file(&entry)?;
        std::os::unix::fs::symlink(root.join("sum.plan"), &entry)?;
        let err = load(&zip, &policy).unwrap_err();
        assert!(format!("{err:#}").contains("regular file"), "{err:#}");
        assert!(entry.is_symlink());
    }
    assert!(
        StagePreparation::immutable_file(target.profile, 4, "relative.plan".into(), |_, _| Ok(()),)
            .is_err()
    );
    Ok(())
}

#[test]
fn managed_tensor_context_respects_bounds_and_releases_rejected_mappings() -> anyhow::Result<()> {
    use nxrt_engine::managed::ManagedPreparation;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    with_consumer(&root)?;
    let target = stage_artifact(&root, "sum", "sum.onnx", "embedded-v1")?;
    let zip = temp.path().join("stages.nxrtpackage");
    pack(&root, &zip)?;
    let grants = Arc::new(Mappings::default());
    let mut entries = stages();
    let mut policy = ManagedPreparation {
        selection: onnx_model_package::SelectionRequest::named("cpu"),
        stages: vec![nxrt_engine::StagePreparation::embedded(
            target.profile.clone(),
            3,
            move |actual, bytes| {
                assert_eq!(actual, &target);
                assert_eq!(bytes, b"plan");
                anyhow::bail!("sum authorization refused")
            },
        )],
    };
    let load = |entries: &[ManagedEntrypoint<'_>]| {
        ManagedWorkflow::open_package_group(&zip, entries, options(grants.clone())?)
    };
    // A deployment miss keeps ordinary planning and shared mappings.
    policy.stages[0].profile.device = "elsewhere".into();
    entries[0].prepared.insert("sum", policy);
    let programs = load(&entries)?;
    assert_eq!(programs.len(), 2);
    assert_eq!(grants.0.load(Ordering::Relaxed), 1);
    drop(programs);
    entries[0].prepared.get_mut("sum").unwrap().stages[0]
        .profile
        .device = "cpu".into();
    let err = load(&entries).err().expect("oversize");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("sum.plan") && msg.contains("read limit"),
        "{msg}"
    );
    assert_eq!(Arc::strong_count(&grants.1), 1);
    entries[0].prepared.get_mut("sum").unwrap().stages[0].byte_limit = 4;
    let err = load(&entries).err().expect("denied");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("sum authorization refused") && msg.contains("component"),
        "{msg}"
    );
    assert_eq!(Arc::strong_count(&grants.1), 1);
    Ok(())
}

// Keep the package open across replacement of its directory entry. A path
// lookup during graph loading or mmap would return the new initializer.
#[cfg(unix)]
#[test]
fn zip_selection_pins_payload_identity_across_replacement() -> anyhow::Result<()> {
    use nxrt_loader::PackageGraphs;
    use nxrt_model_io::PipelineAssets;
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    write_package(&root)?;
    let target = stage_artifact(&root, "sum", "sum.onnx", "embedded-v1")?;
    let path = temp.path().join("model.nxrtpackage");
    pack(&root, &path)?;
    let limits = Default::default();
    let (assets, mut pinned) = PipelineAssets::load_entrypoint(&path, None, &limits)?;
    fs::rename(&path, temp.path().join("first.nxrtpackage"))?;
    fs::write(root.join("bias.bin"), [0; 8])?;
    fs::write(root.join("manifest.json"), "invalid replacement")?;
    fs::write(root.join("sum.plan"), "fake")?;
    pack(&root, &path)?;
    let (_, replacement) = PipelineAssets::load_entrypoint(&path, None, &limits)?;
    let artifacts = pinned.component_artifacts(&assets, "sum", &Default::default())?;
    assert_eq!(
        artifacts.load_prepared(&target, 4, |actual, bytes| actual == &target
            && bytes == b"plan")?,
        onnx_model_package::PreparedSelection::Admitted(b"plan".to_vec())
    );
    let graph = assets.directory.root.join("populate.onnx");
    let load = |root| -> anyhow::Result<_> {
        let mut loader = PackageGraphs::new(root, None);
        let (_, store) = loader.source(&graph, &[], &limits)?;
        Ok(store.named_initializer("offset").unwrap())
    };
    let old = load(pinned.graph_root())?;
    let new = load(replacement.graph_root())?;
    let expected = [0.5f32, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(old.bytes().unwrap(), expected);
    assert_eq!(new.bytes().unwrap(), [0; 8]);
    Ok(())
}

#[path = "package/checkpoint_example.rs"]
mod checkpoint_example;
#[path = "package/generation.rs"]
mod generation;

#[path = "package/branch.rs"]
mod branch;

#[path = "package/bundle.rs"]
mod bundle;

#[path = "package/mixed.rs"]
mod mixed;

#[path = "package/transfer.rs"]
mod transfer;

#[test]
fn checkpoint_matches_loaded_inputs_graphs_and_weights_across_storage() -> anyhow::Result<()> {
    // Simulate a host mistakenly reusing the same deployment digest.
    let scope = [13; 32];
    let root = tempfile::tempdir()?;
    let dir = root.path().join("unpacked");
    let mut doc = write_package(&dir)?;
    let w = &mut doc["pipeline"]["workflow"];
    w["slot_groups"]["history"]["checkpoint"] =
        json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    let cell = &mut w["state"]["accumulator"];
    cell["management"] = json!("workflow");
    cell.as_object_mut().unwrap().remove("release_boundary");
    artifact_seed(&dir, &mut doc)?;
    let archive = root.path().join("original.nxrtpackage");
    pack(&dir, &archive)?;
    let open = |path: &Path| ManagedWorkflow::open_package(path, None, options(Arc::default())?);
    let mut original = open(&dir)?;
    let mut state = original.start(&[])?;
    // An uninitialized session carry is absent. Preserve that fact, and
    // rebind both empty histories to new owners before the first turn.
    let mut empty = original.fork(&state)?;
    original.run_tensors(&mut state, inputs(1.)?)?;
    let cut = original.checkpoint(&state)?;
    let mut moving = original.fork(&state)?;
    let expected = original.run_tensors(&mut state, inputs(2.)?)?;
    // The original admitted seed is independent of later path contents.
    let initial = fs::read(dir.join("initial.f32"))?;
    fs::write(dir.join("initial.f32"), [0; 8])?;
    let mut file = Vec::new();
    original.write_checkpoint(&cut, scope, &mut file, Default::default())?;
    drop((state, original));
    let mut relocated = open(&archive)?;
    // The source writer and its program are both gone. Fork the earlier
    // saved turn directly into this independent load, preserving cursors.
    let short = relocated.plan_checkpoint_fork(&cut, 87).err().unwrap();
    assert!(
        short.to_string().contains("88 Host payload bytes"),
        "{short:#}"
    );
    let plan = relocated.plan_checkpoint_fork(&cut, 88)?;
    assert_eq!(plan.host_copy_bytes(), 88);
    let mut independent = plan.fork()?;
    let mut saved = Vec::new();
    relocated.write_checkpoint(
        &relocated.checkpoint(&independent)?,
        scope,
        &mut saved,
        Default::default(),
    )?;
    assert_eq!(saved, file);
    let forked = relocated.run_tensors(&mut independent, inputs(2.)?)?;
    assert_eq!(
        forked["average"].to_vec_f32()?,
        expected["average"].to_vec_f32()?
    );
    assert_eq!(cut.turn(), 1);
    let plan = relocated.plan_resume(&mut empty, 0)?;
    assert_eq!(
        plan.migrated_slots().collect::<Vec<_>>(),
        [("left", 0), ("right", 0)]
    );
    assert_eq!(
        plan.slot_group_transfers()
            .collect::<anyhow::Result<Vec<_>>>()?,
        [(
            "history",
            nxrt_engine::managed::SlotGroupTransfer {
                migrated_slots: 2,
                ..Default::default()
            }
        ),]
    );
    plan.install()?;
    assert_eq!(empty.turn(), 0);
    relocated.run_tensors(&mut empty, inputs(1.)?)?;
    let mut started = Vec::new();
    relocated.write_checkpoint(
        &relocated.checkpoint(&empty)?,
        scope,
        &mut started,
        Default::default(),
    )?;
    assert_eq!(started, file);

    // 64 B of KV, 8 B of session carry and 16 B of committed output.
    let short = relocated.plan_resume(&mut moving, 87).err().unwrap();
    assert!(
        short.to_string().contains("88 Host payload bytes"),
        "{short:#}"
    );
    let plan = relocated.plan_resume(&mut moving, 88)?;
    assert_eq!(plan.host_copy_bytes(), 88);
    plan.install()?;
    assert_eq!(moving.turn(), 1);
    // Compare the complete canonical cut, including output revision and cursor.
    let mut resumed = Vec::new();
    relocated.write_checkpoint(
        &relocated.checkpoint(&moving)?,
        scope,
        &mut resumed,
        Default::default(),
    )?;
    assert_eq!(resumed, file);
    let live = relocated.run_tensors(&mut moving, inputs(2.)?)?;
    assert_eq!(
        live["average"].to_vec_f32()?,
        expected["average"].to_vec_f32()?
    );
    let mut state = relocated.read_checkpoint(scope, &mut file.as_slice(), Default::default())?;
    assert_eq!(state.turn(), 1);
    let got = relocated.run_tensors(&mut state, inputs(2.)?)?;
    assert_eq!(
        got["average"].to_vec_f32()?,
        expected["average"].to_vec_f32()?
    );
    let mut reject = |path: &Path| -> anyhow::Result<()> {
        let program = open(path)?;
        let err = program.plan_checkpoint_fork(&cut, u64::MAX).err().unwrap();
        assert!(err.to_string().contains("package identity"), "{err:#}");
        let err = program.plan_resume(&mut moving, u64::MAX).err().unwrap();
        assert!(err.to_string().contains("package identity"), "{err:#}");
        assert_eq!(moving.turn(), 2);
        let mut remaining = file.as_slice();
        let error = program
            .read_checkpoint(scope, &mut remaining, Default::default())
            .err()
            .expect("changed content must not recover");
        assert!(error.to_string().contains("package identity"), "{error:#}");
        assert_eq!(remaining.len(), file.len() - 40);
        Ok(())
    };
    reject(&dir)?;
    fs::write(dir.join("initial.f32"), initial)?;
    let weights = fs::read(dir.join("bias.bin"))?;
    fs::write(dir.join("bias.bin"), [0; 8])?;
    let changed = root.path().join("weights.nxrtpackage");
    pack(&dir, &changed)?;
    reject(&changed)?;
    fs::write(dir.join("bias.bin"), weights)?;
    let graph = dir.join("sum.onnx");
    let mut model = nxrt_loader::proto::onnx::ModelProto::decode(fs::read(&graph)?.as_slice())?;
    model.graph.as_mut().unwrap().node[0].op_type = "Sub".into();
    fs::write(graph, model.encode_to_vec())?;
    reject(&dir)?;
    Ok(())
}

#[test]
fn specialized_handoff_refuses_stale_stages_and_preserves_both_slots() -> anyhow::Result<()> {
    use nxrt_engine::StagePreparation;
    use nxrt_session::{SessionResources, apply_dimension_overrides, compute_stage_fingerprint};
    use onnx_model_package::SelectionRequest;
    use std::sync::Mutex;
    let root = tempfile::tempdir()?;
    let dir = root.path();
    fs::write(
        dir.join("bias.bin"),
        [0.5f32, 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    let path = dir.join("pair.onnx");
    fs::write(&path, with_bias(pair_graph_with_rows(None)?, "x")?)?;
    let (source, weights) = nxrt_loader::load_model_with_weights(&path, &Default::default())?;
    let capacity = 16.try_into()?;
    let pages = pool(32)?;
    let receiver = KvOwner::with_store(capacity, Arc::new(pages.clone()));
    let dense = KvOwner::dense(capacity);
    let prepare =
        |rows, owner: &KvOwner, resources: SessionResources| -> anyhow::Result<InvocationSession> {
            let mut graph = source.clone();
            apply_dimension_overrides(&mut graph, &[("x".into(), 2, rows)])?;
            Ok(InvocationSession::new(
                graph,
                weights.clone(),
                resources,
                &[("a", owner.clone()), ("b", owner.clone())],
            )?)
        };
    // Capture the live tensor stage identity, not the opaque source graph.
    let capture = |rows| -> anyhow::Result<Vec<nxrt_session::StageFingerprint>> {
        let stages = Arc::new(Mutex::new(Vec::new()));
        let captured = stages.clone();
        let recorder = SessionResources::from(cpu()?).ep_context_resolver(move |graph, weights| {
            captured
                .lock()
                .unwrap()
                .push(compute_stage_fingerprint(graph, weights)?);
            Ok(None)
        });
        drop(prepare(rows, &receiver, recorder)?);
        let recorded = std::mem::take(&mut *stages.lock().unwrap());
        Ok(recorded)
    };
    let narrow = capture(1)?;
    let wide = capture(4)?
        .into_iter()
        .find(|stage| {
            !narrow.iter().any(|other| other.graph == stage.graph)
                && narrow.iter().any(|other| other.weights == stage.weights)
        })
        .expect("only the specialization changed, with the same weight bindings");
    // Hold the profile constant so that the graph identity alone must
    // disqualify the incompatible artifact before authorization.
    let target = write_stage_target(dir, "pair", "pair.onnx", "specialized", "row-family", wide)?;
    let approvals = Arc::new(AtomicUsize::new(0));
    let open = |rows| -> anyhow::Result<_> {
        let (_, _, artifacts) = nxrt_model_io::open_package_graph_with_artifacts(
            dir,
            Some("pair"),
            &SelectionRequest::named("cpu"),
            &Default::default(),
            None,
        )?;
        let attempts = approvals.clone();
        let stage = StagePreparation::embedded(target.profile.clone(), 4, move |_, _| {
            attempts.fetch_add(1, Ordering::Relaxed);
            anyhow::bail!("matching stage denied")
        });
        prepare(
            rows,
            &receiver,
            SessionResources::from(cpu()?).ep_context_resolver(stage.resolver(artifacts)),
        )
    };
    let mut prompt = prepare(4, &dense, cpu()?.into())?;
    let seed = prompt.empty("a")?;
    let x = Tensor::from_f32(&[1, 1, 4, 2], &[1., 2., 3., 4., 5., 6., 7., 8.])?;
    // Different prefix lengths expose a swapped binding or a partial migration.
    let prior = Tensor::from_f32(&[1, 1, 1, 2], &[10., 11.])?;
    let second = prompt.initial("b", [prior.clone(), prior])?;
    let first = prompt.invoke(&[("x", &x)], &[("a", &seed), ("b", &second)])?;
    let a = first.state("a_out")?;
    let b = first.state("b_out")?;
    let before = a.export()?[0].to_vec_f32();
    // A matching but unauthorized artifact is fatal. A different shape
    // must miss this very same entry and plan from the source.
    let denied = open(4).err().expect("exact stage must reach authorization");
    assert!(
        format!("{denied:#}").contains("matching stage denied"),
        "{denied:#}"
    );
    assert_eq!(approvals.load(Ordering::Relaxed), 1);
    let mut step = open(1)?;
    assert_eq!(approvals.load(Ordering::Relaxed), 1);
    let row = Tensor::from_f32(&[1, 1, 1, 2], &[2., 3.])?;
    let err = step
        .invoke(&[("x", &row)], &[("a", a), ("b", b)])
        .err()
        .expect("foreign owner");
    assert!(err.to_string().contains("foreign KVCache owner"), "{err}");
    let small = KvOwner::dense(3.try_into()?);
    let incompatible = prepare(1, &small, cpu()?.into())?;
    let input = incompatible.shared_state_input("a")?;
    let err = input.plan_migration(a).err().expect("capacity");
    assert!(err.to_string().contains("capacity 3"), "{err}");
    assert_eq!(pages.live_page_counts()?, (0, 0));
    let migrate = |name: &str, value: &StateValue| -> anyhow::Result<StateValue> {
        let input = step.shared_state_input(name)?;
        let mut transfer = input.plan_migration(value)?.expect("dense to pages");
        transfer.bind_host_footprint()?;
        Ok(transfer.stage(&HostTensorAllocator::standalone())?)
    };
    let head = StateSlots::start(&[("first", migrate("a", a)?), ("second", migrate("b", b)?)])?;
    let base = head.pin()?;
    let mut writer = step.bind_slots(&PAIR)?;
    let live = pages.live_page_counts()?;
    assert!(live.0 > 0);
    let ticket = head.reserve(base.version())?;
    let cancel = ticket.cancellation();
    let pending = writer.stage(ticket, &[("x", &row)])?;
    assert_eq!(cancel.cancel(), WriteOutcome::Aborted);
    assert!(pending.publish().is_err());
    assert_eq!(&head.version()?, base.version());
    assert_eq!(pages.live_page_counts()?, live);
    let actual = writer.run(head.reserve(base.version())?, &[("x", &row)])?;
    let mut reference = prepare(1, &dense, cpu()?.into())?;
    let expected = reference.invoke(&[("x", &row)], &[("a", a), ("b", b)])?;
    assert_eq!(
        actual.outputs["z"].as_tensor().unwrap().to_vec_f32(),
        expected.tensor("z")?.to_vec_f32()
    );
    for (slot, out, length) in [("first", "a_out", 4), ("second", "b_out", 5)] {
        assert_eq!(base.get().get(slot)?.history()?.length, length);
        for (x, y) in actual
            .state
            .get()
            .get(slot)?
            .export()?
            .iter()
            .zip(expected.state(out)?.export()?)
        {
            assert_eq!(x.shape, y.shape);
            assert_eq!(x.as_bytes(), y.as_bytes());
        }
    }
    assert_eq!(a.export()?[0].to_vec_f32(), before);
    drop((actual, base, head, writer));
    assert_eq!(pages.live_page_counts()?, (0, 0));
    Ok(())
}

#[test]
fn sdk_inspection_prepares_one_pinned_program_and_rejects_stale_metadata() -> anyhow::Result<()> {
    use nxrt_engine::application::{Availability, InspectedModel, Interface};
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("loop");
    let mut doc = with_consumer(&root)?;
    doc["model"] = json!({"max_sequence_length": 2});
    save(&root, &doc)?;
    let archive = tmp.path().join("pinned.nxrtpackage");
    pack(&root, &archive)?;
    let inspect = |path: &Path| InspectedModel::inspect(path, Default::default());
    let target = nxrt_ir::DeviceId::new(nxrt_ir::DeviceType::Custom(4321), 0);
    let for_device = |request| {
        InspectedModel::inspect_for(&archive, Default::default(), &Default::default(), request)
    };
    let strict = for_device(nxrt_session::DeviceRequest::Require(target))?;
    assert!(
        matches!(&strict.descriptors()[0].availability,Availability::Unavailable{field,..} if field=="execution.device")
    );
    assert!(strict.resolve(None, None).is_err());
    let preferred = for_device(nxrt_session::DeviceRequest::Prefer(target))?;
    assert!(
        preferred.descriptors()[0]
            .execution
            .fallback
            .as_ref()
            .unwrap()
            .contains("4321")
    );
    preferred.prepare_tensors(None)?;
    let pinned = inspect(&archive)?;
    let directory = inspect(&root)?;
    assert_eq!(
        serde_json::to_value(pinned.descriptors())?,
        serde_json::to_value(directory.descriptors())?
    );
    assert_eq!(pinned.descriptors().len(), 2);
    assert!(
        matches!(&pinned.descriptors()[0].availability, Availability::NeedsPreparation{io:Interface::Application(io)} if io.inputs.contains_key("increment"))
    );
    let err = inspect(&root)?.resolve(Some("next"), None).err().unwrap();
    assert!(err.to_string().contains("requires supplied state"));
    let err = inspect(&root)?
        .resolve(None, Some(("nxrt.tensor", 2)))
        .err()
        .unwrap();
    assert!(err.to_string().contains("available entries"));
    let selection = pinned.resolve(None, Some(("nxrt.tensor", 1)))?;
    assert_eq!(selection.descriptor().entry, None);
    fs::rename(&archive, tmp.path().join("old.nxrtpackage"))?;
    fs::write(&archive, b"replacement")?;
    assert!(
        selection
            .prepare_application()?
            .io()
            .outputs
            .contains_key("average")
    );
    doc["model"]["max_sequence_length"] = json!(3);
    save(&root, &doc)?;
    let err = directory
        .resolve(None, None)?
        .prepare_application()
        .err()
        .unwrap();
    assert!(format!("{err:#}").contains("changed after inspection"));
    fs::remove_file(root.join("sum.onnx"))?;
    let selection = inspect(&root)?.resolve(None, None)?;
    let err = selection.prepare_application().err().unwrap();
    assert!(format!("{err:#}").contains("sum.onnx"));
    Ok(())
}

#[test]
fn sdk_inspection_requires_an_unambiguous_compatible_program() -> anyhow::Result<()> {
    use nxrt_engine::application::InspectedModel;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("multi");
    let mut doc = write_package(&root)?;
    doc["model"] = json!({"max_sequence_length":2});
    let mut additional = doc["pipeline"]["workflow"].clone();
    additional.as_object_mut().unwrap().remove("components");
    doc["pipeline"]["additional_workflows"] = json!({"first":additional,"second":additional});
    save(&root, &doc)?;
    let inspect = || InspectedModel::inspect(&root, Default::default());
    assert_eq!(inspect()?.resolve(None, None)?.descriptor().entry, None);
    let selected = inspect()?.resolve(Some("second"), None)?;
    assert_eq!(selected.descriptor().entry.as_deref(), Some("second"));
    assert!(
        selected
            .prepare_application()?
            .io()
            .outputs
            .contains_key("average")
    );
    for name in ["left", "right"] {
        doc["pipeline"]["workflow"]["slot_groups"]["history"]["binding"]["slots"][name]["initializer"] =
            json!("required");
    }
    save(&root, &doc)?;
    let error = inspect()?.resolve(None, None).err().unwrap().to_string();
    assert!(
        error.contains("ambiguous") && error.contains("first") && error.contains("second"),
        "{error}"
    );
    doc["pipeline"]["additional_workflows"]
        .as_object_mut()
        .unwrap()
        .remove("first");
    save(&root, &doc)?;
    assert_eq!(
        inspect()?
            .resolve(None, None)?
            .descriptor()
            .entry
            .as_deref(),
        Some("second")
    );
    Ok(())
}

#[test]
fn sdk_tensor_model_checks_logical_ports_before_independent_calls() -> anyhow::Result<()> {
    use nxrt_engine::application::InspectedModel;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("loop");
    let mut doc = write_package(&root)?;
    doc["model"] = json!({"max_sequence_length": 2});
    save(&root, &doc)?;
    let inspected = InspectedModel::inspect(&root, Default::default())?;
    let descriptors: serde_json::Value = serde_json::from_str(&inspected.describe_json()?)?;
    let io = &descriptors[0]["availability"]["io"];
    assert_eq!(io["inputs"]["increment"]["kind"], "tensor");
    assert_eq!(io["outputs"]["average"]["dtype"], "float32");
    let mut prepared = inspected.prepare_tensors(None)?;
    let delta = Tensor::from_f32(&[1, 1, 1, 2], &[1., 1.])?;
    let query = Tensor::zeros(DataType::Float32, vec![1, 2, 1, 2])?;
    let feeds = [("increment", &delta), ("query", &query)];
    assert!(prepared.run(&feeds, &["average", "average"]).is_err());
    assert!(prepared.run(&[("X", &delta)], &["average"]).is_err());
    for _ in 0..2 {
        assert_eq!(
            prepared.run(&feeds, &["average"])?[0].to_vec_f32(),
            [5.75, 8., 5.75, 8.]
        );
    }
    let fixed = [("increment", &delta)];
    let one = Tensor::from_f32(&[1], &[0.])?;
    let three = Tensor::from_f32(&[3], &[0.; 3])?;
    assert!(prepared.upload("query", &[], &["average"], 16).is_err());
    assert!(prepared.upload("query", &fixed, &["unknown"], 16).is_err());
    assert!(prepared.upload("query", &fixed, &["average"], 15).is_err());
    assert!(prepared.upload("query", &feeds, &["average"], 16).is_err());
    let mut partial = prepared.upload("query", &fixed, &["average"], 16)?;
    partial.push(0, &three)?;
    assert!(partial.finish().is_err());
    let mut upload = prepared.upload("query", &fixed, &["average"], 16)?;
    assert!(upload.push(0, &Tensor::from_i64(&[1], &[1])?).is_err());
    upload.push(0, &three)?;
    assert!(upload.push(2, &one).is_err());
    assert!(upload.push(4, &one).is_err());
    assert!(upload.push(3, &three).is_err());
    upload.push(3, &one)?;
    use nxrt_engine::application::{
        StreamOutcome, StreamRunner, TensorChunk, TensorPacket, UploadRequest,
        transport::{Delivery, Limits},
    };
    let inspected = InspectedModel::inspect(&root, Default::default())?;
    let mut runner = StreamRunner::prepare(move || inspected.prepare_tensors(None), None)?;
    for (offset, budget) in [(2, 16usize), (3, 15), (3, 16)] {
        let mut run = runner.start(UploadRequest {
            fixed: vec![("increment".into(), TensorPacket::copy(&delta)?)],
            input: "query".into(),
            outputs: vec!["average".into()],
            incoming: Limits {
                items: 2.try_into()?,
                bytes: 16.try_into()?,
            },
            output_bytes: budget.try_into()?,
            staging_bytes: 16,
        })?;
        run.input
            .try_send(TensorChunk {
                offset: 0,
                packet: TensorPacket::copy(&three)?,
            })
            .unwrap();
        assert!(matches!(run.output.try_next(), Delivery::Pending));
        run.input
            .try_send(TensorChunk {
                offset,
                packet: TensorPacket::copy(&one)?,
            })
            .unwrap();
        run.input.finish();
        let mut published = false;
        loop {
            let epoch = run.control.epoch();
            match run.output.try_next() {
                Delivery::Pending => run.control.wait(epoch),
                Delivery::Publication(bundle) => {
                    assert!(!published);
                    assert_eq!(bundle.tensors()[0].to_vec_f32(), [5.75, 8., 5.75, 8.]);
                    published = true;
                }
                Delivery::Terminal(outcome) => {
                    assert_eq!(published, offset == 3 && budget == 16);
                    match &*outcome {
                        StreamOutcome::Completed => assert!(published),
                        StreamOutcome::Failed(e) => assert!(
                            !published
                                && e.to_string().contains(if offset == 2 {
                                    "resume at 3"
                                } else {
                                    "16 bytes"
                                }),
                            "{e:#}"
                        ),
                        StreamOutcome::Cancelled => panic!("unexpected cancellation"),
                    }
                    break;
                }
                Delivery::End => panic!("missing terminal"),
            }
        }
    }
    let uploaded = upload.finish()?;
    assert_eq!(
        uploaded[0].to_vec_f32(),
        prepared.run(&feeds, &["average"])?[0].to_vec_f32()
    );
    let limits = nxrt_engine::application::transport::Limits {
        items: 32.try_into()?,
        bytes: 4096.try_into()?,
    };
    let error = prepared
        .run_published(
            &feeds,
            nxrt_engine::application::transport::Limits {
                bytes: 1.try_into()?,
                ..limits
            },
        )
        .err()
        .expect("oversized journal must abort");
    assert!(format!("{error:#}").contains("before commit"), "{error:#}");
    let (outputs, receiver) = prepared.run_published(&feeds, limits)?;
    let reduced = receiver
        .committed()
        .chunks("average", "average")
        .map(|chunk| chunk.to_vec_f32())
        .collect::<Result<Vec<_>, _>>()?
        .concat();
    assert_eq!(reduced, outputs.aggregate("average").unwrap().to_vec_f32()?);
    assert_eq!(reduced, [5.75, 8., 5.75, 8.]);
    Ok(())
}

fn write_activation(root: &Path) -> anyhow::Result<serde_json::Value> {
    fs::write(
        root.join("model.onnx.textproto"),
        r#"ir_version: 11
opset_import { version: 29 }
graph {
  name: "scores"
  node { input: "X" output: "Y" op_type: "Relu" }
  input {
    name: "X"
    type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 4 } } } }
  }
  output {
    name: "Y"
    type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_value: 4 } } } }
  }
}
"#,
    )?;
    let doc = json!(
    {"schema_version":"v2","pipeline":{"workflow":{
      "publication_mode":"commit_only",
      "inputs":{"signal":{"source":{"kind":"application","name":"pixels"},"role":{"kind":"opaque"},
        "contract":{"dtype":"float32","shape":[1,4]}}},
      "outputs":{"scores":{"role":"tensor","stage":"pre_adapter","family":{"kind":"materialized"},
        "contract":{"dtype":"float32","shape":[1,4]}}},
      "components":{"activation":{"implementation":{"kind":"onnx","artifact":"model.onnx.textproto"}}},
      "steps":[{"kind":"invoke","component":"activation","inputs":{"X":"signal"},"outputs":{"Y":"result"}},
               {"kind":"emit","output":"scores","value":"result","mode":"replace"}]
    }}}
    );
    Ok(doc)
}

#[test]
fn sdk_publishes_ordered_events_and_revisions_after_commit() -> anyhow::Result<()> {
    use nxrt_engine::application::{InspectedModel, transport::Limits};
    use nxrt_engine::pipeline::{TypedRevisionOperation as Op, WorkflowOutputPublication as Frame};
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let mut doc = write_activation(root)?;
    let w = &mut doc["pipeline"]["workflow"];
    for (key, role, family, mode) in [
        ("pulse", "event", json!({"kind":"events"}), "event"),
        (
            "draft",
            "tensor",
            json!({"kind":"revisions","version":"1"}),
            "append",
        ),
    ] {
        let mut port = w["outputs"]["scores"].clone();
        port["family"] = family;
        port["role"] = json!(role);
        w["outputs"][key] = port;
        w["steps"]
            .as_array_mut()
            .unwrap()
            .push(json!({"kind":"emit","output":key,"value":"result","mode":mode}));
    }
    save(root, &doc)?;
    let inspect = || InspectedModel::inspect(root, Default::default());
    assert!(inspect()?.prepare_tensors(None).is_err());
    let inspected = inspect()?;
    let desc: serde_json::Value = serde_json::from_str(&inspected.describe_json()?)?;
    assert_eq!(
        desc[0]["availability"]["io"]["families"]["pulse"]["kind"],
        "events"
    );
    assert_eq!(desc[0]["availability"]["io"]["preview"], false);
    assert!(
        inspect()?
            .resolve(None, Some(("nxrt.publications", 1)))?
            .prepare_preview()
            .err()
            .unwrap()
            .to_string()
            .contains("commit_only")
    );
    let mut model = inspected
        .resolve(None, Some(("nxrt.publications", 1)))?
        .prepare_publications()?;
    let input = Tensor::from_f32(&[1, 4], &[-1., 2., 0., 3.])?;
    let feeds = [("pixels", &input)];
    let limits = Limits {
        items: 5.try_into()?,
        bytes: 48.try_into()?,
    };
    assert!(
        model
            .run(
                &feeds,
                Limits {
                    bytes: 47.try_into()?,
                    ..limits
                }
            )
            .is_err()
    );
    for _ in 0..2 {
        let output = model.run(&feeds, limits)?;
        let [
            Frame::Materialized { .. },
            Frame::Event { payload, .. },
            Frame::Revision(first),
            Frame::Revision(last),
        ] = output.publications()
        else {
            panic!("{:?}", output.publications())
        };
        assert_eq!(payload.to_vec_f32()?, [0., 2., 0., 3.]);
        assert_eq!(first.operation, Op::Append);
        assert_eq!(last.operation, Op::Finalize);
        assert_eq!(last.base, first.lineage);
        assert_eq!(last.transaction, first.transaction);
    }

    let w = &mut doc["pipeline"]["workflow"];
    w["publication_mode"] = json!("provisional_revisions");
    w["outputs"] = json!({"draft": w["outputs"]["draft"]});
    w["steps"] = json!([w["steps"][0], w["steps"][3]]);
    save(root, &doc)?;
    assert!(inspect()?.prepare_tensors(None).is_err());
    let finite = nxrt_engine::application::ApplicationModel::open(root, Default::default())
        .err()
        .expect("a direct call cannot fold revision records");
    assert!(
        format!("{finite:#}").contains("nxrt.publications"),
        "{finite:#}"
    );
    let direct = nxrt_engine::Engine::from_workflow_package(
        root,
        None,
        &Default::default(),
        1.try_into()?,
        None,
    )
    .err()
    .expect("direct managed execution must require commit_only");
    assert!(format!("{direct:#}").contains("commit_only"), "{direct:#}");
    let mut model = inspect()?
        .resolve(None, Some(("nxrt.publications", 1)))?
        .prepare_publications()?;
    let err = model
        .run(
            &feeds,
            Limits {
                items: 1.try_into()?,
                ..limits
            },
        )
        .err()
        .expect("finalization needs its own record");
    assert!(format!("{err:#}").contains("before commit"), "{err:#}");
    let output = model.run(
        &feeds,
        Limits {
            items: 2.try_into()?,
            bytes: 16.try_into()?,
        },
    )?;
    let [
        Frame::Revision(first),
        Frame::Revision(last),
        Frame::TransactionCommitted { transaction, .. },
    ] = output.publications()
    else {
        panic!("{:?}", output.publications())
    };
    assert_eq!(last.operation, Op::Finalize);
    assert_eq!(
        first.finality,
        nxrt_engine::pipeline::OutputFinality::Provisional
    );
    assert_eq!(first.transaction, *transaction);
    assert_eq!(last.transaction, *transaction);

    use nxrt_engine::application::{
        Preview, PreviewOutcome, Revision, StreamRun, StreamRunner, TensorPacket,
        transport::Delivery,
    };
    use nxrt_engine::pipeline::{TurnAbortReason, TurnTransactionOutcome as Decision};
    fn next(run: &mut StreamRun<Preview>) -> Delivery<Revision, PreviewOutcome> {
        loop {
            let epoch = run.control.epoch();
            match run.output.try_next() {
                Delivery::Pending => run.control.wait(epoch),
                value => return value,
            }
        }
    }
    let inspected = inspect()?;
    let mut runner = StreamRunner::prepare(
        move || {
            inspected
                .resolve(None, Some(("nxrt.publications", 1)))?
                .prepare_preview()
        },
        None,
    )?;
    let mut too_small = runner.start(Preview {
        inputs: vec![("pixels".into(), TensorPacket::copy(&input)?)],
        queue: Limits {
            bytes: 15.try_into()?,
            ..limits
        },
        journal: limits,
    })?;
    let Delivery::Terminal(t) = next(&mut too_small) else {
        panic!("oversized payload escaped")
    };
    assert!(matches!(
        t.resolution,
        Some(Decision::AbortToBaseline { .. })
    ));
    assert!(format!("{:#}", t.error.as_ref().unwrap()).contains("16 bytes"));
    for cancel in [true, false] {
        let mut run = runner.start(Preview {
            inputs: vec![("pixels".into(), TensorPacket::copy(&input)?)],
            queue: Limits {
                items: 1.try_into()?,
                bytes: 16.try_into()?,
            },
            journal: limits,
        })?;
        let held = match next(&mut run) {
            Delivery::Publication(frame) => frame,
            Delivery::Terminal(t) => panic!("{t:?}"),
            _ => panic!("missing revision"),
        };
        assert_eq!(
            held.payload.as_ref().unwrap().to_vec_f32(),
            [0., 2., 0., 3.]
        );
        let tx = held.transaction;
        assert!(run.control.outcome().is_none());
        if cancel {
            run.control.cancel();
            let Delivery::Terminal(t) = next(&mut run) else {
                panic!("missing rollback")
            };
            let Some(Decision::AbortToBaseline {
                transaction,
                reason,
                streams,
                ..
            }) = &t.resolution
            else {
                panic!("{t:?}")
            };
            assert_eq!(*transaction, tx);
            assert_eq!(*reason, TurnAbortReason::Cancellation);
            assert_eq!(streams[0].output, "draft");
            assert_eq!(streams[0].head, 0);
            assert!(t.error.is_some());
            drop(held);
        } else {
            drop(held);
            let Delivery::Publication(end) = next(&mut run) else {
                panic!("missing finalization")
            };
            assert_eq!(end.operation, Op::Finalize);
            let Delivery::Terminal(t) = next(&mut run) else {
                panic!("missing commit")
            };
            assert!(
                matches!(t.resolution,Some(Decision::Committed{transaction,..}) if transaction==tx),
                "{t:?}"
            );
            assert!(t.error.is_none());
        }
    }
    Ok(())
}

#[test]
fn classification_is_explicit_and_shares_the_dynamic_execution() -> anyhow::Result<()> {
    use nxrt_engine::application::{InspectedModel, classification};
    use nxrt_session::Tensor;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    write_activation(root)?;
    let mut doc: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../mobile/native/tests/classifier.json"
    ))?;
    let inspect = || InspectedModel::inspect(root, Default::default());
    let mut direct = doc.clone();
    direct["interfaces"] = json!({});
    save(root, &direct)?;
    assert!(inspect()?.prepare_classifier().is_err());
    doc["interfaces"]["classify"]["parameters"]["logits"] = json!("wrong");
    save(root, &doc)?;
    assert!(
        inspect()?
            .prepare_classifier()
            .err()
            .unwrap()
            .to_string()
            .contains("wrong")
    );
    assert!(inspect()?.prepare_tensors(None).is_ok());
    doc["interfaces"]["classify"]["parameters"]["logits"] = json!("scores");
    save(root, &doc)?;
    let mut classifier = inspect()?.prepare_classifier()?;
    let input = Tensor::from_f32(&[1, 4], &[-1., 2., 0., 3.])?;
    assert!(classifier.run(&[("X", &input)], &["indices"]).is_err());
    let mut tensors = inspect()?.prepare_tensors(None)?;
    let mut upload = tensors.upload("pixels", &[], &["scores"], 16)?;
    upload.push(0, &Tensor::from_f32(&[2], &[-1., 2.])?)?;
    upload.push(2, &Tensor::from_f32(&[2], &[0., 3.])?)?;
    assert_eq!(upload.finish()?[0].to_vec_f32(), [0., 2., 0., 3.]);
    let result = classifier.classify(&input)?;
    assert_eq!(result.indices, [3, 1, 0, 2]);
    let mut dynamic = inspect()?
        .resolve(None, Some((classification::ID, 1)))?
        .prepare_classifier()?;
    let values = dynamic.run(&[("input", &input)], &["probabilities", "indices"])?;
    assert_eq!(values[0].try_as_slice_f32().unwrap(), result.probabilities);
    assert_eq!(values[1].to_vec_i64(), result.indices);
    let mut config = nxrt_engine::EngineConfig::default();
    config
        .disabled_workflow_drivers
        .insert(format!("{}@1", classification::ID));
    let disabled = || InspectedModel::inspect(root, config.clone());
    assert!(disabled()?.prepare_classifier().is_err());
    disabled()?.prepare_tensors(None)?;
    doc["interfaces"]["classify"]["requirement"] = json!("required");
    save(root, &doc)?;
    assert!(disabled()?.prepare_tensors(None).is_err());
    doc["interfaces"]["classify"]["parameters"]["labels"] =
        json!({"path":"classes.txt","format":"lines"});
    save(root, &doc)?;
    fs::write(root.join("classes.txt"), "zero\none\n")?;
    assert!(
        inspect()?
            .prepare_classifier()
            .err()
            .unwrap()
            .to_string()
            .contains("4 labels")
    );
    fs::write(root.join("classes.txt"), "zero\none\ntwo\nthree\n")?;
    let ranking = inspect()?.prepare_classifier()?.classify(&input)?;
    assert_eq!(ranking.labels.unwrap(), ["three", "one", "zero", "two"]);
    Ok(())
}

#[test]
fn promptable_segmentation_reuses_features_and_only_commits_valid_edits() -> anyhow::Result<()> {
    use nxrt_engine::application::{InspectedModel, promptable_segmentation::ID};
    use nxrt_session::Tensor;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fs::write(
        root.join("edit.onnx.textproto"),
        r#"
ir_version: 11
opset_import {version:29}
graph {
 name: "subtract_prompt"
 input {name:"base" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:2}}}}}
 input {name:"xy" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:2}}}}}
 node {input:"base" input:"xy" output:"out" op_type:"Sub"}
 output {name:"out" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:2}}}}}
}"#,
    )?;
    let map = json!({"dtype":"float32","shape":[1,1,2]});
    let size = json!({"dtype":"int64","shape":[2]});
    let mut doc = json!({
        "schema_version":"v3",
        "interfaces":{"photo":{"contract":"pkg.nxrt.promptable_segmentation@1",
            "programs":{"encode":"vision","points":"first","box":"rectangle","refine_points":"again"}}},
        "components":{"edit":{"graph":"edit.onnx.textproto"}},
        "programs":{
            "vision":{
                "inputs":{"rgb":{"dtype":"uint8","shape":[1,1,2,3]}},
                "constants":{"value":{"dtype":"float32","shape":[1,1,2],"fill":0.75}},
                "outputs":{"features":map},
                "body":[{"emit":{"output":"features","value":"value"}}]},
            "rectangle":{
                "inputs":{"features":map,"size":size,"box":{"dtype":"float32","shape":[4]}},
                "outputs":{"mask":map,"feedback":map},
                "body":[{"emit":{"output":"mask","value":"features"}},{"emit":{"output":"feedback","value":"features"}}]}
        }
    });
    for (name, base) in [("first", "features"), ("again", "feedback")] {
        let mut step = json!({
            "inputs":{"features":map,"size":size,"points":{"dtype":"float32","shape":[1,2]},"labels":{"dtype":"int64","shape":[1]}},
            "outputs":{"mask":map,"feedback":map},
            "body":[{"invoke":{"component":"edit","inputs":{"base":base,"xy":"points"},"outputs":{"out":"prediction"}}},
                {"emit":{"output":"mask","value":"prediction"}},{"emit":{"output":"feedback","value":"prediction"}}]
        });
        if name == "again" {
            step["inputs"]["feedback"] = map.clone();
        }
        doc["programs"][name] = step;
    }
    save(root, &doc)?;
    let inspect = || InspectedModel::inspect(root, Default::default());
    let rgb = Tensor::from_raw(nxrt_ir::DataType::Uint8, vec![1, 1, 2, 3], &[0; 6])?;
    let xy = Tensor::from_f32(&[1, 2], &[0.25, 0.125])?;
    let sign = Tensor::from_i64(&[1], &[1])?;
    let bbox = Tensor::from_f32(&[4], &[0., 0., 1., 1.])?;
    let mut model = inspect()?.prepare_promptable_segmentation()?;
    assert_eq!(model.interface().edits, ["box", "points", "refine_points"]);
    assert_eq!(
        model.interface().point_counts["points"],
        nxrt_metadata::program::Dim::Fixed(1)
    );
    assert!(model.edit(0, None, Some(&bbox), false).is_err());
    assert_eq!(model.encode(&rgb)?.to_vec_i64(), [1]);
    let prompts = Some((&xy, &sign));
    assert!(model.edit(1, prompts, None, true).is_err());
    assert!(model.edit(1, prompts, Some(&bbox), false).is_err());
    let invalid = Tensor::from_f32(&[4], &[1., 0., 0., 1.])?;
    assert!(model.edit(1, None, Some(&invalid), false).is_err());
    let invalid_sign = Tensor::from_i64(&[1], &[-1])?;
    assert!(
        model
            .edit(1, Some((&xy, &invalid_sign)), None, false)
            .is_err()
    );
    let (first, rev) = model.edit(1, prompts, None, false)?;
    assert_eq!(first.to_vec_f32(), [0.5, 0.625]);
    assert_eq!(rev.to_vec_i64(), [2]);
    assert!(model.edit(1, prompts, None, false).is_err());
    for value in [f32::NAN, -0.5, 1.1, 0.75] {
        let bad = Tensor::from_f32(&[1, 2], &[value, 0.])?;
        // 0.75 is a valid coordinate but produces a negative probability.
        assert!(model.edit(2, Some((&bad, &sign)), None, true).is_err());
    }
    let (second, rev) = model.edit(2, prompts, None, true)?;
    assert_eq!(second.to_vec_f32(), [0.25, 0.5]);
    assert_eq!(rev.to_vec_i64(), [3]);
    assert_eq!(
        model.edit(3, None, Some(&bbox), false)?.0.to_vec_f32(),
        [0.75; 2]
    );
    model.clear();
    assert!(model.edit(4, prompts, None, true).is_err());
    assert_eq!(model.encode(&rgb)?.to_vec_i64(), [5]);
    assert!(model.edit(5, prompts, None, true).is_err());
    assert!(model.encode(&bbox).is_err());
    assert!(model.edit(5, prompts, None, false).is_err());
    let mut dynamic = inspect()?
        .resolve(Some("photo"), Some((ID, 1)))?
        .prepare_finite()?;
    let revision = dynamic.run(&[("rgb", &rgb)], &["revision"])?;
    let edit = dynamic.run(
        &[("box", &bbox), ("revision", &revision[0])],
        &["mask", "revision"],
    )?;
    let refined = dynamic.run(
        &[("points", &xy), ("labels", &sign), ("previous", &edit[1])],
        &["mask", "revision"],
    )?;
    assert_eq!(refined[0].to_vec_f32(), first.to_vec_f32());
    assert_eq!(refined[1].to_vec_i64(), [3]);
    let mut box_only = doc.clone();
    box_only["interfaces"]["photo"]["programs"] = json!({"encode":"vision","box":"rectangle"});
    let rectangle = &mut box_only["programs"]["rectangle"];
    rectangle["outputs"]
        .as_object_mut()
        .unwrap()
        .remove("feedback");
    rectangle["body"].as_array_mut().unwrap().pop();
    save(root, &box_only)?;
    let mut simple = inspect()?.prepare_promptable_segmentation()?;
    simple.encode(&rgb)?;
    assert_eq!(
        simple.edit(1, None, Some(&bbox), false)?.0.to_vec_f32(),
        [0.75; 2]
    );
    assert!(simple.edit(2, None, Some(&bbox), true).is_err());

    doc["programs"]["again"]["inputs"]["feedback"]["shape"] = json!([2]);
    save(root, &doc)?;
    assert!(
        inspect()
            .and_then(|m| m.prepare_promptable_segmentation())
            .is_err()
    );
    Ok(())
}

#[test]
fn semantic_segmentation_preserves_source_coordinates_and_validates_ids() -> anyhow::Result<()> {
    use nxrt_engine::application::{InspectedModel, semantic_segmentation};
    use nxrt_session::Tensor;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fs::write(
        root.join("categories.onnx.textproto"),
        r#"
ir_version: 11
opset_import { version: 29 }
graph {
  name: "dominant_channel"
  input {name: "canvas" type {tensor_type {elem_type:2 shape {dim {dim_value:1} dim {dim_value:2} dim {dim_value:3} dim {dim_value:3}}}}}
  node {input:"canvas" output:"scores" op_type:"Cast" attribute {name:"to" type:INT i:1}}
  node {input:"scores" output:"out" op_type:"ArgMax" attribute {name:"axis" type:INT i:3} attribute {name:"keepdims" type:INT i:0}}
  output {name:"out" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_value:2} dim {dim_value:3}}}}}
}"#,
    )?;
    let mut doc = json!({
      "schema_version":"v3","default":"segment",
      "interfaces":{"pixels":{"program":"segment","contract":"pkg.nxrt.semantic_segmentation@1",
        "parameters":{"rgb":"source","classes":"ids","labels":["red","green"],"ignore_index":2}}},
      "components":{"segment":{"graph":"categories.onnx.textproto"}},
      "programs":{"segment":{
        "inputs":{"source":{"dtype":"uint8","shape":[1,2,3,3]}},
        "outputs":{"ids":{"dtype":"int64","shape":[1,2,3]}},
        "body":[{"invoke":{"component":"segment","inputs":{"canvas":"source"},"outputs":{"out":"map"}}},
          {"emit":{"output":"ids","value":"map"}}]
      }}
    });
    let inspect = || InspectedModel::inspect(root, Default::default());
    save(root, &doc)?;
    let input = Tensor::from_raw(
        nxrt_ir::DataType::Uint8,
        vec![1, 2, 3, 3],
        &[8, 0, 0, 0, 9, 0, 0, 0, 5, 0, 4, 1, 4, 4, 1, 1, 1, 3],
    )?;
    let mut model = inspect()?.prepare_semantic_segmentation()?;
    assert_eq!(model.interface().labels, ["red", "green"]);
    assert_eq!(model.interface().ignore_index, Some(2));
    let map = model.segment(&input)?;
    assert_eq!(map.shape, [1, 2, 3]);
    assert_eq!(map.to_vec_i64(), [0, 1, 2, 1, 0, 2]);
    let selected = inspect()?.resolve(None, Some((semantic_segmentation::ID, 1)))?;
    let descriptor = serde_json::to_string(selected.descriptor())?;
    assert!(descriptor.contains(r#""labels":["red","green"]"#));
    let mut driver = selected.prepare_finite()?;
    assert!(driver.run(&[("source", &input)], &["ids"]).is_err());
    assert!(driver.run(&[("rgb", &input)], &["mask"]).is_err());
    assert_eq!(
        driver.run(&[("rgb", &input)], &["classes"])?[0].as_bytes(),
        map.as_bytes()
    );

    doc["interfaces"]["pixels"]["parameters"]["ignore_index"] = json!(255);
    save(root, &doc)?;
    let err = inspect()?
        .prepare_semantic_segmentation()?
        .segment(&input)
        .err()
        .unwrap();
    assert!(err.to_string().contains("class ID 2 at pixel 2"), "{err}");
    doc["interfaces"]["pixels"]["parameters"]["ignore_index"] = json!(1);
    save(root, &doc)?;
    assert!(inspect()?.prepare_semantic_segmentation().is_err());
    doc["interfaces"]["pixels"]["parameters"]["ignore_index"] = json!(2);
    doc["programs"]["segment"]["outputs"]["ids"]["shape"] = json!([1, 3, 2]);
    save(root, &doc)?;
    assert!(inspect()?.prepare_semantic_segmentation().is_err());
    Ok(())
}

#[test]
fn foreground_requires_aligned_canvas_and_probabilities() -> anyhow::Result<()> {
    use nxrt_engine::application::{InspectedModel, foreground};
    use nxrt_session::Tensor;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fs::write(
        root.join("mask.onnx.textproto"),
        r#"
ir_version: 11
opset_import { version: 29 }
graph {
  name: "red"
  input {name: "canvas" type {tensor_type {elem_type: 2 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:2} dim {dim_value:3}}}}}
  initializer {name:"channel" data_type:7 dims:1 int64_data:0}
  node {input:"canvas" input:"channel" output:"red" op_type:"Gather" attribute {name:"axis" type:INT i:3}}
  node {input:"red" output:"values" op_type:"Cast" attribute {name:"to" type:INT i:1}}
  node {input:"values" output:"out" op_type:"Transpose" attribute {name:"perm" type:INTS ints:0 ints:3 ints:1 ints:2}}
  output {name:"out" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:1} dim {dim_value:2}}}}}
}"#,
    )?;
    let mut doc = json!({
      "schema_version":"v3","default":"segment",
      "interfaces":{"foreground":{"program":"segment","contract":"pkg.nxrt.foreground@1","parameters":{"rgb":"pixels","mask":"alpha"}}},
      "components":{"segment":{"graph":"mask.onnx.textproto"}},
      "programs":{"segment":{
        "inputs":{"pixels":{"dtype":"uint8","shape":[1,1,2,3]}},
        "outputs":{"alpha":{"dtype":"float32","shape":[1,1,1,2]}},
        "body":[{"invoke":{"component":"segment","inputs":{"canvas":"pixels"},"outputs":{"out":"prob"}}},
            {"emit":{"output":"alpha","value":"prob"}}]
      }}
    });
    let inspect = || InspectedModel::inspect(root, Default::default());
    save(root, &doc)?;
    let mut typed = inspect()?.prepare_foreground()?;
    let input = |x| {
        Tensor::from_raw(
            nxrt_ir::DataType::Uint8,
            vec![1, 1, 2, 3],
            &[0, 99, 99, x, 99, 99],
        )
    };
    assert!(typed.segment(&input(2)?).is_err());
    let rgb = input(1)?;
    let mask = typed.segment(&rgb)?;
    assert_eq!(mask.try_as_slice_f32().unwrap(), [0., 1.]);
    let mut dynamic = inspect()?
        .resolve(None, Some((foreground::ID, 1)))?
        .prepare_finite()?;
    assert!(dynamic.run(&[("pixels", &rgb)], &["mask"]).is_err());
    assert_eq!(
        dynamic.run(&[("rgb", &rgb)], &["mask"])?[0].as_bytes(),
        mask.as_bytes()
    );
    doc["programs"]["segment"]["outputs"]["alpha"]["shape"] = json!([1, 1, 2, 1]);
    save(root, &doc)?;
    assert!(
        inspect()?
            .prepare_foreground()
            .err()
            .unwrap()
            .to_string()
            .contains("aligned")
    );
    Ok(())
}

#[test]
fn character_synthesis_is_bound_before_running() -> anyhow::Result<()> {
    use nxrt_engine::application::{InspectedModel, synthesis};
    use nxrt_session::Tensor;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fs::write(
        root.join("voice.onnx.textproto"),
        r#"
ir_version: 11
opset_import { version: 29 }
graph {
 name:"trace"
 input {name:"tokens" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"seq"}}}}}
 input {name:"mask" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"seq"}}}}}
 node {input:"tokens" input:"mask" output:"valid" op_type:"Mul"}
 node {input:"valid" output:"wave" op_type:"Cast" attribute {name:"to" type:INT i:1}}
 output {name:"wave" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"seq"}}}}}
}"#,
    )?;
    let input = json!({"dtype":"int64","shape":[1,"seq"]});
    let mut doc = json!({
      "schema_version":"v3","default":"main",
      "components":{"speaker":{"graph":"voice.onnx.textproto"}},
      "interfaces":{"voice":{"program":"main","contract":"pkg.nxrt.synthesis.characters@1","parameters":{
        "ids":"ids","mask":"valid","waveform":"pcm","sample_rate":22050,
        "alphabet":"ka","lowercase_ascii":true,"separators":" ,!","blank":4,
        "vocabulary":"symbols.json","max_utf8_bytes":10
      }}},
      "programs":{"main":{
        "inputs":{"ids":input,"valid":input},
        "outputs":{"pcm":{"dtype":"float32","shape":[1,"seq"]}},
        "body":[{"invoke":{"component":"speaker","inputs":{"tokens":"ids","mask":"valid"},"outputs":{"wave":"result"}}},
            {"emit":{"output":"pcm","value":"result"}}]
      }}
    });
    let inspect = || InspectedModel::inspect(root, Default::default());
    save(root, &doc)?;
    assert!(inspect()?.prepare_synthesis().is_err());
    fs::write(root.join("symbols.json"), r#"{"k":0,"a":26," ":19}"#)?;
    let mut typed = inspect()?.prepare_synthesis()?;
    for text in ["", "!!!", "K2", "你好", "aaaaaaaaaaa"] {
        assert!(typed.synthesize(text).is_err());
    }
    let text = " K, a!";
    let wave = typed.synthesize(text)?;
    assert_eq!(wave.sample_rate, 22050);
    assert_eq!(
        wave.samples.try_as_slice_f32().unwrap(),
        [4., 0., 4., 19., 4., 26., 4.]
    );
    assert_eq!(
        typed.synthesize("a")?.samples.try_as_slice_f32().unwrap(),
        [4., 26., 4.]
    );
    let old = inspect()?;
    doc["interfaces"]["voice"]["parameters"]["max_utf8_bytes"] = json!(12);
    save(root, &doc)?;
    // The inspected declaration is immutable. Reinspection sees the new limit.
    let longer = "aaaaaaaaaaa";
    assert!(old.prepare_synthesis()?.synthesize(longer).is_err());
    inspect()?.prepare_synthesis()?.synthesize(longer)?;
    let mut dynamic = inspect()?
        .resolve(None, Some((synthesis::ID, 1)))?
        .prepare_finite()?;
    let bytes = Tensor::from_raw(nxrt_ir::DataType::Uint8, vec![text.len()], text.as_bytes())?;
    let values = dynamic.run(&[("text", &bytes)], &["sample_rate", "samples"])?;
    assert_eq!(values[0].to_vec_i64(), [22050]);
    assert_eq!(values[1].as_bytes(), wave.samples.as_bytes());
    Ok(())
}

#[test]
fn host_tensor_adapters_are_local_versioned_and_bound_once() -> anyhow::Result<()> {
    use nxrt_engine::application::{
        ApplicationIo, InspectedModel, TensorContract, TensorExecutor, TensorModel, TensorRegistry,
    };
    use nxrt_session::Tensor;
    #[derive(serde::Serialize)]
    struct Output {
        source: String,
    }
    struct Reader(TensorModel, Output);
    impl TensorContract for Output {
        const ID: &'static str = "org.example.readout";
        const VERSION: u32 = 3;
        fn inspect(
            parameters: &nxrt_metadata::program::Parameters,
            io: &ApplicationIo,
        ) -> anyhow::Result<Self> {
            let source: String =
                serde_json::from_value(parameters.get("output").cloned().unwrap_or_default())?;
            anyhow::ensure!(
                io.outputs.contains_key(&source),
                "bind output {source} to a declared port"
            );
            Ok(Self { source })
        }
        fn prepare(self, model: TensorModel) -> anyhow::Result<Box<dyn TensorExecutor>> {
            Ok(Box::new(Reader(model, self)))
        }
    }
    impl TensorExecutor for Reader {
        fn run(
            &mut self,
            inputs: &[(&str, &Tensor)],
            outputs: &[&str],
        ) -> anyhow::Result<Vec<Tensor>> {
            anyhow::ensure!(outputs == ["readout"], "select readout");
            self.0.run(inputs, &[&self.1.source])
        }
    }
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    write_activation(root)?;
    let mut doc = json!({
        "schema_version":"v3", "default":"raw",
        "components":{"activation":{"graph":"model.onnx.textproto"}},
        "programs":{"raw":{
            "inputs":{"X":{"dtype":"float32","shape":[1,4]}},
            "outputs":{"Y":{"dtype":"float32","shape":[1,4]}},
            "body":[{"invoke":{"component":"activation","inputs":{"X":"X"},"outputs":{"Y":"out"}}},
                    {"emit":{"output":"Y","value":"out"}}]
        }, "recognize":{
            "inputs":{"pixels":{"dtype":"float32","shape":[1,4]}},
            "outputs":{"scores":{"dtype":"float32","shape":[1,4]}},
            "body":[{"invoke":{"component":"activation","inputs":{"X":"pixels"},"outputs":{"Y":"result"}}},
                    {"emit":{"output":"scores","value":"result"}}]
        }},
        "interfaces":{}
    });
    let mut registry = TensorRegistry::default();
    registry.register::<Output>()?;
    assert!(
        registry
            .register::<Output>()
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    let inspect = || InspectedModel::inspect_with(root, Default::default(), &registry);
    let contract = Some((Output::ID, Output::VERSION));
    for (version, key, error) in [
        ("4", "scores", "no workflow"),
        ("3", "missing", "bind output"),
        ("3", "scores", ""),
    ] {
        doc["interfaces"]["read"] = json!({"program":"recognize",
            "contract":format!("{}@{version}", Output::ID),"parameters":{"output":key}});
        save(root, &doc)?;
        assert!(
            InspectedModel::inspect(root, Default::default())?
                .resolve(None, contract)
                .is_err()
        );
        if !error.is_empty() {
            assert!(
                inspect()?
                    .resolve(None, contract)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains(error)
            );
            inspect()?.prepare_tensors(None)?;
        }
    }
    doc["interfaces"]["read"]["requirement"] = json!("required");
    save(root, &doc)?;
    assert!(
        InspectedModel::inspect(root, Default::default())?
            .prepare_tensors(None)
            .is_err()
    );
    inspect()?.prepare_tensors(None)?;
    let inspected = inspect()?;
    assert!(inspected.describe_json()?.contains(r#""source":"scores""#));
    let selection = inspected.resolve(None, contract)?;
    drop(registry);
    let mut model = selection.prepare_finite()?;
    let input = Tensor::from_f32(&[1, 4], &[-1., 2., 0., 3.])?;
    assert!(model.run(&[("pixels", &input)], &["scores"]).is_err());
    assert_eq!(
        model.run(&[("pixels", &input)], &["readout"])?[0].to_vec_f32(),
        [0., 2., 0., 3.]
    );
    Ok(())
}

#[test]
fn tensor_map_streams_before_eof_and_recovers_after_backpressure() -> anyhow::Result<()> {
    use nxrt_engine::application::{
        InspectedModel, StreamOutcome, StreamRun, StreamRunner, TensorMap, TensorPacket,
        transport::{Delivery, Limits},
    };
    use nxrt_session::Tensor;
    use std::time::{Duration, Instant};
    fn next(run: &mut StreamRun<TensorMap>) -> Delivery<TensorPacket, StreamOutcome> {
        loop {
            let epoch = run.control.epoch();
            match run.output.try_next() {
                Delivery::Pending => run.control.wait(epoch),
                ready => return ready,
            }
        }
    }
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    save(root, &write_activation(root)?)?;
    let inspected = InspectedModel::inspect(root, Default::default())?;
    let mut runner = StreamRunner::prepare(move || inspected.prepare_tensors(None), None)?;
    let limits = Limits {
        items: 1usize.try_into()?,
        bytes: 16usize.try_into()?,
    };
    let request = || TensorMap {
        input: "pixels".into(),
        output: "scores".into(),
        incoming: limits,
        outgoing: limits,
    };
    assert!(
        runner
            .start(TensorMap {
                output: "missing".into(),
                ..request()
            })
            .is_err()
    );
    let packet = || TensorPacket::copy(&Tensor::from_f32(&[1, 4], &[-1., 2., 0., 3.])?);
    let mut run = runner.start(request())?;
    assert!(runner.start(request()).is_err());
    run.input.try_send(packet()?).unwrap();
    let Delivery::Publication(held) = next(&mut run) else {
        panic!("expected live output")
    };
    assert_eq!(held.tensor().to_vec_f32(), [0., 2., 0., 3.]);
    run.input.try_send(packet()?).unwrap();
    let start = Instant::now();
    while run.control.metrics().output.blocked_attempts == 0 {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    }
    run.control.cancel();
    assert!(
        matches!(next(&mut run),Delivery::Terminal(s) if matches!(*s,StreamOutcome::Cancelled))
    );
    drop(held);
    for bytes in [15usize, 16] {
        let mut run = runner.start(TensorMap {
            outgoing: Limits {
                bytes: bytes.try_into()?,
                ..limits
            },
            ..request()
        })?;
        run.input.try_send(packet()?).unwrap();
        run.input.finish();
        if bytes == 15 {
            assert!(
                matches!(next(&mut run),Delivery::Terminal(s) if matches!(&*s,StreamOutcome::Failed(e) if e.to_string().contains("16 bytes")))
            );
        } else {
            assert!(matches!(next(&mut run), Delivery::Publication(_)));
            assert!(
                matches!(next(&mut run),Delivery::Terminal(s) if matches!(*s,StreamOutcome::Completed))
            );
        }
    }
    let mut pending = runner.start(request())?;
    runner.close();
    runner.close();
    assert!(
        matches!(next(&mut pending), Delivery::Terminal(s) if matches!(*s, StreamOutcome::Cancelled))
    );
    assert!(runner.start(request()).is_err());
    Ok(())
}

#[test]
#[ignore = "requires NXRT_PCM_CTC with a staged workflow and brother.wav normalized to audio.f32"]
fn pcm_ctc_sample() -> anyhow::Result<()> {
    use nxrt_engine::{application::InspectedModel, transcription::acoustic};
    use nxrt_session::Tensor;
    let root = std::path::PathBuf::from(std::env::var("NXRT_PCM_CTC")?);
    let bytes = fs::read(root.join("audio.f32"))?;
    let pcm = Tensor::from_raw(nxrt_ir::DataType::Float32, vec![1, bytes.len() / 4], &bytes)?;
    let mut model = InspectedModel::inspect(&root, Default::default())?
        .resolve(None, Some((acoustic::ID, 1)))?
        .prepare_acoustic()?;
    assert!(model.transcribe(&pcm, 8000).is_err());
    assert_eq!(model.transcribe(&pcm, 16000)?, "where is my brother now");
    let silence = Tensor::from_f32(&[1, 8000], &vec![0.; 8000])?;
    assert!(model.transcribe(&silence, 16000)?.is_empty());
    assert_eq!(model.transcribe(&pcm, 16000)?, "where is my brother now");
    let mut config = nxrt_engine::EngineConfig::default();
    config
        .disabled_workflow_drivers
        .insert("pkg.nxrt.speech.ctc@1".into());
    let mut direct = InspectedModel::inspect(&root, config)?.prepare_tensors(Some("recognize"))?;
    let run = |model: &mut nxrt_engine::application::TensorModel, clip: &Tensor| {
        model.run(&[("pcm", clip)], &["logprobs"])
    };
    let scores = run(&mut direct, &pcm)?;
    let quiet = run(&mut direct, &silence)?;
    assert_eq!(scores[0].shape[2], 1025);
    assert!(quiet[0].shape[1] > 0 && quiet[0].shape[1] < scores[0].shape[1]);
    assert_eq!(scores[0].as_bytes(), run(&mut direct, &pcm)?[0].as_bytes());
    Ok(())
}

#[test]
fn pcm_ctc_binds_blank_marker_and_vocabulary_before_inference() -> anyhow::Result<()> {
    use nxrt_engine::{application::InspectedModel, transcription::acoustic};
    use nxrt_session::Tensor;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fs::write(
        root.join("model.onnx.textproto"),
        r#"ir_version: 11
opset_import { version: 29 }
graph {
  name: "framing"
  initializer {name: "dims" data_type: 7 dims: 3 int64_data: 1 int64_data: -1 int64_data: 3}
  node { input: "X" input: "dims" output: "Y" op_type: "Reshape" }
  input { name: "X" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_param: "samples" } } } } }
  output { name: "Y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } dim { dim_param: "frames" } dim { dim_value: 3 } } } } }
}
"#,
    )?;
    let mut doc = json!({
        "schema_version":"v3", "default":"recognize",
        "components":{"activation":{"graph":"model.onnx.textproto"}},
        "programs":{"recognize":{
            "inputs":{"pixels":{"dtype":"float32","shape":[1,"samples"]}},
            "outputs":{"scores":{"dtype":"float32","shape":[1,"frames",3]}},
            "body":[{"invoke":{"component":"activation","inputs":{"X":"pixels"},"outputs":{"Y":"result"}}},
                    {"emit":{"output":"scores","value":"result"}}]
        }},
        "interfaces":{"listen":{"program":"recognize","contract":"pkg.nxrt.speech.ctc@1","parameters":{
            "pcm":"pixels","sample_rate":8000,"max_samples":15,"classes":3,"blank_id":3,
            "logits":"scores","tokens":"table.txt","word_marker":"_"
        }}}
    });
    let inspect = || InspectedModel::inspect(root, Default::default());
    save(root, &doc)?;
    assert!(inspect()?.prepare_acoustic().is_err());
    doc["interfaces"]["listen"]["parameters"]["blank_id"] = json!(0);
    save(root, &doc)?;
    fs::write(root.join("table.txt"), "blank 0\n_a 1\nb 1")?;
    assert!(inspect()?.prepare_acoustic().is_err());
    fs::write(root.join("table.txt"), "blank 0\n_a 1\nb 2")?;
    let mut config = nxrt_engine::EngineConfig::default();
    config
        .disabled_workflow_drivers
        .insert("pkg.nxrt.speech.ctc@1".into());
    let restricted = || InspectedModel::inspect(root, config.clone());
    assert!(restricted()?.prepare_acoustic().is_err());
    let mut scores = restricted()?.prepare_tensors(Some("recognize"))?;
    let signal = Tensor::from_f32(&[1, 3], &[0., 1., 0.])?;
    assert_eq!(
        scores.run(&[("pixels", &signal)], &["scores"])?[0].shape,
        [1, 1, 3]
    );
    doc["interfaces"]["listen"]["requirement"] = json!("required");
    save(root, &doc)?;
    assert!(restricted()?.prepare_tensors(None).is_err());
    let mut model = inspect()?.prepare_acoustic()?;
    let clip = Tensor::from_f32(
        &[1, 15],
        &[0., 1., 0., 0., 1., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.],
    )?;
    assert!(model.transcribe(&clip, 16000).is_err());
    assert!(
        model
            .transcribe(&Tensor::from_f32(&[1, 18], &[0.; 18])?, 8000)
            .is_err()
    );
    assert!(
        model
            .transcribe(&Tensor::from_f32(&[1, 3], &[f32::NAN; 3])?, 8000)
            .is_err()
    );
    assert_eq!(model.transcribe(&clip, 8000)?, "a ab");
    let rate = Tensor::from_i64(&[1], &[8000])?;
    let mut dynamic = inspect()?
        .resolve(None, Some((acoustic::ID, 1)))?
        .prepare_finite()?;
    let out = dynamic.run(&[("sample_rate", &rate), ("pcm", &clip)], &["text"])?;
    assert_eq!(out[0].shape, [4]);
    Ok(())
}

#[test]
fn prepared_feedback_is_bounded_transactional_and_optional() -> anyhow::Result<()> {
    use nxrt_engine::application::InspectedModel;
    use nxrt_metadata::program::feedback::{CONTRACT, ID};
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    fs::write(
        root.join("model.onnx.textproto"),
        r#"
ir_version: 11
opset_import { version: 29 }
graph {
  name: "append"
  input { name: "prior" type { tensor_type { elem_type: 1 shape { dim { dim_param: "past" } } } } }
  input { name: "x" type { tensor_type { elem_type: 1 shape { dim { dim_param: "n" } } } } }
  node { op_type: "Concat" input: "prior" input: "x" output: "sum" attribute { name: "axis" type: INT i: 0 } }
  output { name: "sum" type { tensor_type { elem_type: 1 shape { dim { dim_param: "total" } } } } }
}"#,
    )?;
    let vector = |n: &str| json!({"dtype":"float32","shape":[n]});
    let mut doc = json!({
        "schema_version":"v3","default":"step",
        "components":{"append":{"graph":"model.onnx.textproto"}},
        "programs":{"step":{
            "inputs":{"prior":vector("past"),"x":vector("n")},
            "outputs":{"next":vector("total")},
            "body":[{"invoke":{"component":"append","inputs":{"prior":"prior","x":"x"},"outputs":{"sum":"out"}}},
                    {"emit":{"output":"next","value":"out"}}]
        }},
        "interfaces":{"feedback":{
            "programs":{"initial":"step","advance":"step"},"contract":CONTRACT,
            "parameters":{"bindings":{"prior":{"output":"next","initial":"zeros",
                "hints":{"recurrence":{"kind":"bounded","axis":0,"max":"3"}}}}}
        }}
    });
    save(root, &doc)?;
    let open = || {
        InspectedModel::inspect(root, Default::default())?
            .resolve(Some("feedback"), Some((ID, 1)))?
            .prepare_finite()
    };
    let mut model = open()?;
    let pair = Tensor::from_f32(&[2], &[1., 2.])?;
    let one = Tensor::from_f32(&[1], &[3.])?;
    let first = model.run(&[("x", &pair)], &["next"])?;
    assert!(
        model
            .run(&[("x", &one), ("prior", &pair)], &["next"])
            .is_err()
    );
    assert!(model.run(&[("x", &one)], &["missing"]).is_err());
    assert!(model.run(&[("x", &pair)], &["next"]).is_err());
    assert_eq!(
        model.run(&[("x", &one)], &["next"])?[0].to_vec_f32(),
        [1., 2., 3.]
    );
    assert_eq!(first[0].to_vec_f32(), [1., 2.]);
    assert_eq!(
        open()?.run(&[("x", &one)], &["next"])?[0].to_vec_f32(),
        [3.]
    );
    let mut config = nxrt_engine::EngineConfig::default();
    config.disabled_workflow_drivers.insert(CONTRACT.into());
    let direct = || InspectedModel::inspect(root, config.clone())?.prepare_tensors(Some("step"));
    assert_eq!(
        direct()?.run(&[("prior", &pair), ("x", &one)], &["next"])?[0].to_vec_f32(),
        [1., 2., 3.]
    );
    doc["interfaces"]["feedback"]["requirement"] = json!("required");
    save(root, &doc)?;
    assert!(direct().is_err());
    Ok(())
}

#[test]
fn paired_slot_discovery_requires_a_complete_read_only_acoustic_cut() -> anyhow::Result<()> {
    use nxrt_engine::application::InspectedModel;
    let source =
        include_str!("../../../../../../../mobile/catalog/workflows/nanoFeatures/paired.json");
    let mut doc: serde_json::Value = serde_json::from_str(source)?;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    doc["interfaces"]["encoder_decoder"]["parameters"]["epoch"] = json!({
        "immutable_group":"clip","append_group":"tokens","mask":"valid"
    });
    doc["state"] = json!({
        "memory":{"type":"pkg.nxrt.state.KVCache","initial":"empty"},
        "history":{"type":"pkg.nxrt.state.KVCache","initial":"empty"}
    });
    doc["groups"] = json!({
        "clip":{"members":["memory"],"fork":true},
        "tokens":{"members":["history"],"fork":true,"recover_with":["clip"]}
    });
    doc["components"]["nanoEncoder"]["slots"] =
        json!({"memory":{"input":"prior","successor":"next"}});
    doc["components"]["nanoDecoder"]["slots"] = json!({
        "memory":{"input":"memory"},"history":{"input":"prior","successor":"next"}
    });
    let mask = json!({"dtype":"int32","shape":[1,"rows"]});
    let encode = &mut doc["programs"]["encode"];
    encode["inputs"]["attention_mask"] = json!({"dtype":"bool","shape":[1,"frames"]});
    encode["outputs"]
        .as_object_mut()
        .unwrap()
        .remove("last_hidden_state");
    encode["outputs"]["valid"] = mask.clone();
    let decode = &mut doc["programs"]["decode"];
    let ids = decode["inputs"]["input_ids"].clone();
    decode["inputs"] = json!({"input_ids":ids,"position_ids":ids,"valid":mask});
    decode["outputs"] = json!({"logits":decode["outputs"]["logits"]});
    for (key, component) in [("encode", "nanoEncoder"), ("decode", "nanoDecoder")] {
        let p = &mut doc["programs"][key];
        let inputs = p["inputs"]
            .as_object()
            .unwrap()
            .keys()
            .map(|k| (k.clone(), json!(k)))
            .collect::<serde_json::Map<_, _>>();
        let outputs = p["outputs"]
            .as_object()
            .unwrap()
            .keys()
            .map(|k| (k.clone(), json!(format!("row.{k}"))))
            .collect::<serde_json::Map<_, _>>();
        let mut body =
            vec![json!({"invoke":{"component":component,"inputs":inputs,"outputs":outputs}})];
        body.extend(
            outputs
                .iter()
                .map(|(key, value)| json!({"emit":{"output":key,"value":value}})),
        );
        p["body"] = json!(body);
    }
    let inspect = |doc: &serde_json::Value| -> anyhow::Result<_> {
        save(root, doc)?;
        InspectedModel::discover_speech(root, &Default::default())
    };
    assert!(inspect(&doc)?.is_some());
    for (field, value, reason) in [
        ("/groups/clip/fork", json!(false), "denies fork"),
        (
            "/groups/tokens/recover_with",
            json!([]),
            "acoustic dependency",
        ),
        (
            "/components/nanoDecoder/slots/memory",
            json!({"input":"memory","successor":"mutated"}),
            "publish only",
        ),
        (
            "/programs/decode/inputs/valid/dtype",
            json!("int64"),
            "valid",
        ),
    ] {
        let mut invalid = doc.clone();
        *invalid.pointer_mut(field).unwrap() = value;
        let Err(error) = inspect(&invalid) else {
            panic!("accepted {field}")
        };
        assert!(format!("{error:#}").contains(reason), "{field}: {error:#}");
    }
    Ok(())
}

#[test]
fn paired_utterances_bind_one_recognizer_clock_and_window() -> anyhow::Result<()> {
    use nxrt_engine::transcription::utterances::Utterances;
    let source =
        include_str!("../../../../../../../mobile/catalog/workflows/nanoFeatures/paired.json");
    let doc: serde_json::Value = serde_json::from_str(source)?;
    let open = |doc: &serde_json::Value| Utterances::open(&serde_json::to_vec(doc)?, 16000, 480000);
    assert_eq!(open(&doc)?.packet_limit(), 1600);
    for (path, value) in [
        ("/programs/decode", json!("encode")),
        ("/parameters/recognizer", json!("captions")),
        ("/parameters/recognizer", json!("missing")),
        ("/parameters/segments/maximum_samples", json!(241600)),
        ("/parameters/segments/sample_rate", json!(8000)),
        ("/contract", json!("pkg.nxrt.speech.utterances@2")),
    ] {
        let mut changed = doc.clone();
        *changed["interfaces"]["captions"].pointer_mut(path).unwrap() = value;
        assert!(open(&changed).is_err(), "{path}");
    }
    let mut duplicate = doc.clone();
    duplicate["interfaces"]["duplicate"] = doc["interfaces"]["captions"].clone();
    assert!(open(&duplicate).is_err());
    Ok(())
}

#[test]
fn paired_speech_checks_roles_axes_and_driver_requirements_before_loading() -> anyhow::Result<()> {
    use nxrt_engine::application::InspectedModel;
    use nxrt_metadata::transcription::paired::ID;
    let source =
        include_str!("../../../../../../../mobile/catalog/workflows/nanoFeatures/paired.json");
    let mut doc: serde_json::Value = serde_json::from_str(source)?;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let inspect = |doc: &serde_json::Value, disabled: bool| -> anyhow::Result<_> {
        save(root, doc)?;
        let mut config = nxrt_engine::EngineConfig::default();
        if disabled {
            config.disabled_workflow_drivers.insert(format!("{ID}@1"));
        }
        InspectedModel::inspect(root, config)
    };
    doc["default"] = json!("decode");
    inspect(&doc, false)?.resolve(None, Some((ID, 1)))?;
    let captions = Some((nxrt_engine::transcription::utterances::ID, 1));
    let mut named = doc.clone();
    named["interfaces"]["second"] = doc["interfaces"]["encoder_decoder"].clone();
    named["interfaces"]["captions"]["parameters"]["recognizer"] = json!("second");
    let choice = inspect(&named, false)?.resolve(Some("captions"), captions)?;
    let descriptor = serde_json::to_value(choice.descriptor())?;
    assert_eq!(descriptor["availability"]["io"]["recognizer"], "second");
    assert!(
        inspect(&named, true)?
            .resolve(Some("captions"), captions)
            .is_err()
    );
    named["interfaces"]["captions"]["parameters"]["segments"]["draft_samples"] = json!([1]);
    assert!(
        inspect(&named, false)?
            .resolve(Some("captions"), captions)
            .is_err()
    );
    inspect(&named, false)?.resolve(Some("second"), Some((ID, 1)))?;

    for (field, replacement) in [
        (
            "/interfaces/encoder_decoder/programs/decode",
            json!("encode"),
        ),
        (
            "/interfaces/encoder_decoder/parameters/epoch/feedback/cache0",
            json!(1),
        ),
        (
            "/interfaces/encoder_decoder/parameters/vocab_size",
            json!(16383),
        ),
        ("/interfaces/encoder_decoder/parameters/eos", json!(16384)),
        (
            "/interfaces/encoder_decoder/parameters/alignment/component",
            json!("unknown"),
        ),
        (
            "/interfaces/encoder_decoder/parameters/alignment/classes",
            json!(14960),
        ),
        (
            "/programs/decode/inputs/encoder_hidden_states/shape/2",
            json!(32),
        ),
    ] {
        let mut invalid = doc.clone();
        *invalid.pointer_mut(field).unwrap() = replacement;
        assert!(
            inspect(&invalid, false)?
                .resolve(None, Some((ID, 1)))
                .is_err(),
            "{field}"
        );
        inspect(&invalid, false)?.resolve(Some("encode"), Some(("nxrt.tensor", 1)))?;
    }
    assert!(inspect(&doc, true)?.resolve(None, Some((ID, 1))).is_err());
    inspect(&doc, true)?.resolve(Some("decode"), Some(("nxrt.tensor", 1)))?;
    doc["interfaces"]["encoder_decoder"]["requirement"] = json!("required");
    assert!(
        inspect(&doc, true)?
            .resolve(Some("decode"), Some(("nxrt.tensor", 1)))
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires the staged paired speech package and 16 kHz samples"]
fn paired_audio_epochs() -> anyhow::Result<()> {
    use nxrt_engine::application::InspectedModel;
    let root = std::path::PathBuf::from(std::env::var("NXRT_PAIRED")?);
    let open = || InspectedModel::inspect(&root, Default::default())?.prepare_speech();
    let mut model = open()?;
    let pcm = |lang: &str| -> anyhow::Result<Vec<f32>> {
        let bytes = fs::read(root.join(format!("{lang}.f32")))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect())
    };
    let a = model.encode(&pcm("en")?, 16000)?;
    let b = model.encode(&pcm("zh")?, 16000)?;
    let mut first = model.start(&a, Some("en"), None)?;
    let mut second = model.start(&b, Some("zh"), None)?;
    while first.stop().is_none() || second.stop().is_none() {
        model.step(&mut first)?;
        model.step(&mut second)?;
    }
    for (cursor, lang) in [(&first, "en"), (&second, "zh")] {
        let text = model.text(cursor)?;
        let units = model.timestamps(cursor)?;
        eprintln!("{lang}: {text} ({} units)", units.len());
        assert!(!text.trim().is_empty() && !units.is_empty());
    }
    let replay = model.transcribe(&a, Some("en"), None)?;
    assert_eq!(first.tokens(), replay.tokens());
    assert_eq!(model.text(&first)?, model.text(&replay)?);
    drop(model);
    let mut other = open()?;
    assert!(other.start(&a, Some("en"), None).is_err());
    assert!(other.step(&mut first).is_err());
    assert!(other.text(&replay).is_err());
    Ok(())
}

#[test]
fn transducer_roles_resolve_independently_of_default_and_fail_closed() -> anyhow::Result<()> {
    use nxrt_engine::application::InspectedModel;
    use nxrt_engine::transcription::transducer::ID;
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    write_activation(root)?;
    fs::write(root.join("symbols.txt"), "a 0\nb 1\nc 2\nd 3\n")?;
    let vector = json!({"dtype":"float32","shape":[1,4]});
    let mut doc = json!({
        "schema_version":"v3","default":"mix",
        "components":{"positive":{"graph":"model.onnx.textproto"}},
        "programs":{
            "listen":{
                "inputs":{"wave":{"dtype":"float32","shape":[4]},"memory":vector},
                "constants":{"chunk":{"dtype":"float32","shape":[1,1,4],"fill":1.0}},
                "outputs":{"rows":{"dtype":"float32","shape":[1,1,4]},"memory":vector},
                "body":[{"emit":{"output":"rows","value":"chunk"}},{"emit":{"output":"memory","value":"memory"}}]
            },
            "seed":{
                "inputs":{"ids":{"dtype":"int64","shape":[1,1]}},
                "constants":{"one":{"dtype":"float32","shape":[1,4],"fill":1.0}},
                "outputs":{"prediction":vector},
                "body":[{"emit":{"output":"prediction","value":"one"}}]
            },
            "mix":{
                "inputs":{"x":vector,"y":vector},
                "outputs":{"result":vector},
                "body":[{"invoke":{"component":"positive","inputs":{"X":"x"},"outputs":{"Y":"out"}}},
                        {"emit":{"output":"result","value":"out"}}]
            }
        },
        "interfaces":{"captions":{
            "programs":{"encode":"listen","predict":"seed","join":"mix"},
            "contract":format!("{ID}@1"),
            "parameters":{"sample_rate":8000,"window":4,"hop":2,"reflect":1,"flush":4,
                "pcm":"wave","frames":"rows","feedback":"matching_zero","history":"ids",
                "seed":[0],"prediction":"prediction","frame":"x","context":"y","scores":"result",
                "classes":4,"tokens":"symbols.txt","extra_rows":0,"skip":[3],"silent":[],"word_marker":"_"}
        }}
    });
    save(root, &doc)?;
    let inspect = || InspectedModel::inspect(root, Default::default());
    let profile = inspect()?
        .resolve(Some("captions"), Some((ID, 1)))?
        .prepare_transducer()?;
    assert_eq!(profile.profile().hop, 2);
    let mut config = nxrt_engine::EngineConfig::default();
    config.disabled_workflow_drivers.insert(format!("{ID}@1"));
    let disabled = InspectedModel::inspect(root, config)?;
    disabled.prepare_tensors(Some("mix"))?;
    let mut wrong = doc.clone();
    wrong["interfaces"]["captions"]["programs"]["predict"] = json!("mix");
    save(root, &wrong)?;
    let error = inspect()?
        .resolve(Some("captions"), Some((ID, 1)))
        .err()
        .unwrap();
    assert!(error.to_string().contains("ids"), "{error:#}");
    inspect()?.prepare_tensors(Some("mix"))?;
    doc["programs"]["listen"]["outputs"]["memory"]["optional"] = json!(true);
    doc["interfaces"]["captions"]["requirement"] = json!("required");
    save(root, &doc)?;
    let error = inspect()?.resolve(Some("mix"), None).err().unwrap();
    assert!(error.to_string().contains("memory"), "{error:#}");
    Ok(())
}

#[test]
#[ignore = "requires NXRT_TRANSDUCER with pinned programs, vocabulary and zh/en/ja.f32"]
fn transducer_packet_parity() -> anyhow::Result<()> {
    use nxrt_engine::{
        application::{
            InspectedModel, StreamOutcome, StreamRunner,
            transport::{Delivery, Limits},
        },
        transcription::{paired::PcmPacket, transducer::Request},
    };
    let root = std::path::PathBuf::from(std::env::var("NXRT_TRANSDUCER")?);
    let mut audio = Vec::new();
    for lang in ["zh", "en", "ja"] {
        let bytes = fs::read(root.join(format!("{lang}.f32")))?;
        audio.extend(
            bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap())),
        );
        audio.extend(std::iter::repeat_n(0., 32000));
    }
    let mut runner = StreamRunner::prepare(
        move || InspectedModel::inspect(&root, Default::default())?.prepare_transducer(),
        None,
    )?;
    let mut reference = None;
    for size in [1600, 4093] {
        let mut run = runner.start(Request {
            sample_rate: 16000,
            max_window_samples: 32000.try_into()?,
            line_break_after: Some(30.try_into()?),
            input: Limits {
                items: 400.try_into()?,
                bytes: 2400000.try_into()?,
            },
            output: Limits {
                items: 1.try_into()?,
                bytes: 4096.try_into()?,
            },
        })?;
        for (i, v) in audio.chunks(size).enumerate() {
            run.input
                .try_send(PcmPacket {
                    offset: (i * size) as u64,
                    samples: v.into(),
                })
                .unwrap();
        }
        run.input.finish();
        let mut steps = Vec::new();
        loop {
            let epoch = run.control.epoch();
            match run.output.try_next() {
                Delivery::Pending => run.control.wait(epoch),
                Delivery::Publication(s) => steps.push((s.delta.clone(), s.flushing)),
                Delivery::Terminal(status) => {
                    assert!(matches!(&*status, StreamOutcome::Completed), "{status:?}");
                    break;
                }
                Delivery::End => panic!("missing transducer outcome"),
            }
        }
        let text = steps.iter().map(|s| s.0.as_str()).collect::<String>();
        eprintln!("{size}: {text}");
        // The first window includes 120 reflected samples, then each
        // publication consumes a 5,120 sample hop, including the final drain.
        let windows = |padding| 1 + (audio.len() + 120 + padding - 7440) / 5120;
        assert_eq!(windows(0), 100);
        assert_eq!(steps.len(), windows(16000));
        for (i, (_, flushing)) in steps.iter().enumerate() {
            assert_eq!(*flushing, i >= windows(0), "window {i}");
        }
        for word in ["研究", "LIGHT", "看板"] {
            assert!(text.contains(word), "{word} in {text}");
        }
        if let Some(expected) = &reference {
            assert_eq!(&steps, expected);
        }
        reference = Some(steps);
    }
    Ok(())
}

#[test]
#[ignore = "requires NXRT_GREEDY_TEXT with a staged catalog decoder and tokenizer"]
fn greedy_text_restarts_after_early_close() -> anyhow::Result<()> {
    use nxrt_engine::application::{
        InspectedModel, StreamOutcome, StreamRunner, TokenPrompt, TokenRendering, TokenStream,
        transport::{Delivery, Limits},
    };
    let root = std::path::PathBuf::from(std::env::var("NXRT_GREEDY_TEXT")?);
    let mut runner = StreamRunner::prepare(
        move || {
            InspectedModel::inspect(&root, Default::default())?
                .resolve(None, None)?
                .prepare_finite()
        },
        None,
    )?;
    let request = |limit| TokenStream {
        rendering: TokenRendering::WithPrompt,
        interface: "generate".into(),
        step: None,
        selection: Default::default(),
        prompt: TokenPrompt::Text {
            prompt: "Once upon a time".into(),
            max_tokens: 64.try_into().unwrap(),
        },
        limit,
        output: Limits {
            items: 1.try_into().unwrap(),
            bytes: 4096.try_into().unwrap(),
        },
    };
    assert!(runner.start_tokens(request(94)).is_err());
    let mut first = None;
    for cancel in [true, false] {
        let mut run = runner.start_tokens(request(6))?;
        let mut count = 0;
        let mut text = String::new();
        loop {
            let epoch = run.control.epoch();
            match run.output.try_next() {
                Delivery::Pending => run.control.wait(epoch),
                Delivery::Publication(step) => {
                    assert_eq!(step.consumed, 4 + count);
                    assert_eq!(step.feedback_bytes, step.consumed * 4096);
                    text = step
                        .text
                        .as_deref()
                        .expect("prompt-inclusive snapshot")
                        .to_owned();
                    if count == 0 {
                        if let Some(token) = first {
                            assert_eq!(step.token, token);
                        }
                        first = Some(step.token);
                    }
                    count += 1;
                    if cancel {
                        run.control.cancel();
                    }
                }
                Delivery::Terminal(outcome) => {
                    assert!(
                        matches!(
                            (&*outcome, cancel),
                            (StreamOutcome::Cancelled, true) | (StreamOutcome::Completed, false)
                        ),
                        "{outcome:?}"
                    );
                    break;
                }
                Delivery::End => panic!("missing text outcome"),
            }
        }
        if !cancel {
            assert_eq!(count, 6);
            assert!(
                text.starts_with("Once upon a time, there was a little girl"),
                "{text}"
            );
        }
    }
    Ok(())
}

#[test]
fn video_caption_tracks_drafts_time_and_terminal_turns() -> anyhow::Result<()> {
    use nxrt_engine::application::{
        InspectedModel,
        video_caption::{ID, Update},
    };
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    // The first four channels encode an event, the remaining two its payload.
    fs::write(
        root.join("video.onnx.textproto"),
        r#"
ir_version: 11
opset_import {version:29}
graph {
 name: "video"
 input {name:"frame" type {tensor_type {elem_type:2 shape {dim {dim_value:1} dim {dim_value:1} dim {dim_value:2} dim {dim_value:3}}}}}
 initializer {name:"shape" data_type:7 dims:1 int64_data:6}
 initializer {name:"sizes" data_type:7 dims:2 int64_data:4 int64_data:2}
 node {input:"frame" input:"shape" output:"all" op_type:"Reshape"}
 node {input:"all" input:"sizes" output:"fields" output:"payload" op_type:"Split"}
 node {input:"fields" output:"header" op_type:"Cast" attribute {name:"to" type:INT i:7}}
 output {name:"header" type {tensor_type {elem_type:7 shape {dim {dim_value:4}}}}}
 output {name:"payload" type {tensor_type {elem_type:2 shape {dim {dim_value:2}}}}}
}"#,
    )?;
    let mut doc = json!({
        "schema_version":"v3",
        "interfaces":{"live":{"contract":"pkg.nxrt.video_caption@1","program":"frame",
            "parameters":{"source":"ase","target":"en"}}},
        "components":{"step":{"graph":"video.onnx.textproto"}},
        "programs":{"frame":{
            "inputs":{"rgb":{"dtype":"uint8","shape":[1,1,2,3]},"clock":{"dtype":"int64","shape":[2]}},
            "outputs":{"event":{"dtype":"int64","shape":[4]},"text":{"dtype":"uint8","shape":[2]}},
            "body":[{"invoke":{"component":"step","inputs":{"frame":"rgb"},"outputs":{"header":"h","payload":"p"}}},
                {"emit":{"output":"event","value":"h"}},{"emit":{"output":"text","value":"p"}}]
        }}
    });
    save(root, &doc)?;
    let select =
        || InspectedModel::inspect(root, Default::default())?.resolve(Some("live"), Some((ID, 1)));
    let mut driver = select()?.prepare_video_caption()?;
    assert_eq!(driver.interface().languages.source, "ase");
    let rgb = |data: [u8; 6]| Tensor::from_raw(nxrt_ir::DataType::Uint8, vec![1, 1, 2, 3], &data);
    let idle = rgb([0; 6])?;
    assert!(driver.push(&idle, -1, false).is_err());
    assert_eq!(driver.push(&idle, 0, false)?, Update::Idle);
    assert!(driver.push(&idle, 0, false).is_err());
    for (t, c) in [(2, b'a'), (7, b'b')] {
        assert_eq!(
            driver.push(&rgb([1, 1, t, 1, c, 0])?, i64::from(t), false)?,
            Update::Draft {
                start_us: 1,
                end_us: i64::from(t),
                text: char::from(c).to_string()
            }
        );
    }
    assert_eq!(driver.push(&idle, 8, false)?, Update::Idle);
    assert_eq!(
        driver.push(&rgb([3, 0, 0, 0, 0, 0])?, 9, false)?,
        Update::Retract
    );
    let commit = rgb([2, 10, 20, 2, b'h', b'i'])?;
    assert_eq!(
        driver.push(&commit, 21, false)?,
        Update::Commit {
            start_us: 10,
            end_us: 20,
            text: "hi".into()
        }
    );
    assert!(driver.push(&commit, 22, false).is_err());
    assert!(driver.push(&idle, 23, false).is_err());
    for (invalid, last, reason) in [
        ([1, 0, 0, 1, 255, 0], false, "UTF-8"),
        ([1, 0, 0, 3, 65, 66], false, "capacity"),
        ([2, 1, 2, 1, 65, 0], false, "observed"),
        ([3, 0, 0, 0, 0, 0], false, "retract"),
        ([1, 0, 0, 1, 65, 0], true, "draft"),
    ] {
        let mut fresh = select()?.prepare_video_caption()?;
        let error = fresh.push(&rgb(invalid)?, 0, last).unwrap_err();
        assert!(error.to_string().contains(reason), "{error:#}");
        assert!(fresh.push(&idle, 1, false).is_err());
    }
    let mut end = select()?.prepare_video_caption()?;
    end.push(&rgb([1, 0, 0, 1, 65, 0])?, 0, false)?;
    assert!(end.push(&idle, 1, true).is_err());
    let mut restarted = select()?.prepare_video_caption()?;
    restarted.push(&idle, 0, false)?;
    assert!(matches!(
        restarted.push(&commit, 20, true)?,
        Update::Commit { .. }
    ));
    assert!(restarted.push(&idle, 21, false).is_err());
    let mut finite = select()?.prepare_finite()?;
    let clock = Tensor::from_i64(&[2], &[0, 1])?;
    let feeds = [("clock", &clock), ("rgb", &idle)];
    let out = finite.run(&feeds, &["event", "text"])?;
    assert_eq!(out[1].try_as_host_bytes()?, [0, 0]);
    assert!(
        finite
            .run(
                &[("clock", &Tensor::from_i64(&[2], &[1, 0])?), ("rgb", &idle)],
                &["event", "text"]
            )
            .is_err()
    );
    doc["programs"]["frame"]["inputs"]["clock"]["shape"] = json!([1]);
    save(root, &doc)?;
    assert!(select().and_then(|s| s.prepare_video_caption()).is_err());
    Ok(())
}
