//! Runnable example for docs/genai/WORKFLOW_CHECKPOINTS.md.
use anyhow::{Context, Result};
use nxrt_engine::{
    Engine, EngineConfig, GenerateOptions, GeneratePrompt, GenerateRequest, NativeStateFilePolicy,
    WorkflowStateFileLimits, managed::ManagedKvStorage,
};
use std::{fs::File, io::Seek, path::Path};

fn open(package: &Path, storage: ManagedKvStorage) -> Result<Engine> {
    let config = EngineConfig {
        native_state_files: NativeStateFilePolicy::Required,
        managed_kv: storage,
        page_size: 2,
        ..Default::default()
    };
    Engine::from_workflow_package(package, None, &config, 32.try_into()?, None)
}

fn request() -> GenerateRequest {
    GenerateRequest {
        prompt: GeneratePrompt::TokenIds(vec![1, 2, 3]),
        options: GenerateOptions {
            temperature: 0.0,
            max_new_tokens: 3,
            ..Default::default()
        },
    }
}

fn save_turn(
    package: &Path,
    path: &Path,
    limits: WorkflowStateFileLimits,
    turn: GenerateRequest,
) -> Result<()> {
    let mut engine = open(package, ManagedKvStorage::Paged)?;
    let id = engine.create_session()?;
    let first = engine.generate_in_session(id, turn)?;

    // A failed write must leave the previous file available.
    let dir = path
        .parent()
        .context("choose a checkpoint path in a writable directory")?;
    let mut staged = tempfile::NamedTempFile::new_in(dir)?;
    let saved = engine.write_workflow_session_state(id, &mut staged, limits)?;
    staged.as_file().sync_all()?;
    staged.persist(path)?;
    println!(
        "first {:?}, saved {} logical tokens",
        first.token_ids.as_slice(),
        saved.logical_tokens
    );
    Ok(())
}

fn resume_turn(
    package: &Path,
    path: &Path,
    limits: WorkflowStateFileLimits,
    turn: GenerateRequest,
) -> Result<Vec<u32>> {
    let mut engine = open(package, ManagedKvStorage::Contiguous)?;
    let mut file = File::open(path)?;
    let cost = engine.estimate_workflow_slot_restore(&mut file, limits)?;
    println!("destination slot peak {} bytes", cost.host.peak_bytes());
    anyhow::ensure!(
        cost.fits_limit(),
        "choose a smaller store or increase the slot restore budget"
    );
    file.rewind()?;
    let id = engine.create_session()?;
    let restored = engine.restore_workflow_session_state(id, &mut file, limits)?;
    let second = engine.generate_in_session(id, turn)?;
    println!(
        "restored {} logical tokens, next {:?}",
        restored.logical_tokens,
        second.token_ids.as_slice()
    );
    Ok(second.token_ids.as_slice().to_vec())
}

#[test]
fn resume_on_another_store() -> Result<()> {
    use super::workflow_package::{fixture, pack, save};

    // Build a small self-contained package using the repository's test producer.
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("source");
    let mut doc = fixture(&root)?;
    doc["pipeline"]["workflow"]["slot_groups"]["history"]["checkpoint"] =
        serde_json::json!({"adapter":"pkg.nxrt.state.slots","version":"1"});
    save(&root, &doc)?;
    let package = temp.path().join("model.nxrtpackage");
    pack(&root, &package)?;

    let path = temp.path().join("turn.state");
    let limits = WorkflowStateFileLimits {
        max_restore_slot_host_bytes: Some(64 * 1024 * 1024),
        ..Default::default()
    };
    save_turn(&package, &path, limits, request())?;
    let resumed = resume_turn(&package, &path, limits, request())?;

    // A fresh session sees the same prompt but starts with empty history.
    let mut control = open(&package, ManagedKvStorage::Dense)?;
    let id = control.create_session()?;
    let first = control.generate_in_session(id, request())?;
    let next = control.generate_in_session(id, request())?;
    assert_eq!(first.token_ids.as_slice(), [4, 5]);
    assert_ne!(resumed, first.token_ids.as_slice());
    println!("uninterrupted next {:?}", next.token_ids.as_slice());
    assert_eq!(resumed, next.token_ids.as_slice());
    Ok(())
}

#[test]
fn stream_one_value() -> Result<()> {
    use nxrt_session::{
        HostTensorAllocator, Tensor,
        state::{InvocationSession, KvOwner},
    };

    // Load just the decode graph. No workflow metadata is passed to either session.
    let temp = tempfile::tempdir()?;
    super::workflow_package::fixture(temp.path())?;
    let (graph, weights) = nxrt_loader::load_model_ir_bytes_with_weights(
        &std::fs::read(temp.path().join("decode.onnx"))?,
        temp.path(),
        &Default::default(),
    )?;
    let open = || -> Result<_> {
        Ok(InvocationSession::new(
            graph.clone(),
            weights.clone(),
            super::cpu()?,
            &[("a", KvOwner::dense(32.try_into()?))],
        )?)
    };
    let row = |x| Tensor::from_f32(&[1, 1, 1, 2], &[x, 0.]);
    let query = row(0.)?;
    let first = row(2.)?;
    let second = row(4.)?;
    let mut source = open()?;
    let empty = source.empty("a")?;
    let initial = source.invoke(&[("q", &query), ("x", &first)], &[("a", &empty)])?;
    let history = initial.state("a_out")?.clone();
    let mut destination = open()?;
    let feeds = [("q", &query), ("x", &second)];
    let allocator = HostTensorAllocator::standalone();

    use std::io::{BufWriter, Seek, Write};

    let input = destination.shared_state_input("a")?;
    let shape = history.history()?;
    input.check_exact_kv_import(shape)?;
    let mut file = tempfile::tempfile()?;
    {
        let mut writer = BufWriter::new(&mut file);
        history.write_kv_rows(&allocator, &mut writer)?;
        writer.flush()?;
    }
    file.rewind()?;
    let cost = input.kv_row_import_footprint(shape)?;
    let peak = u128::from(cost.retained_bytes) + u128::from(cost.scratch_bytes);
    anyhow::ensure!(
        peak <= 64 * 1024 * 1024,
        "KV restore needs {peak} Host bytes"
    );
    let restored = input.read_kv_rows_with_limit(shape, &allocator, &mut file, Some(cost))?;
    let result = destination.invoke(&feeds, &[("a", &restored)])?;

    assert_eq!(result.tensor("z")?.to_vec_f32(), [3., 0.]);
    assert_eq!(result.state("a_out")?.history()?.length, 2);
    assert_eq!(history.history()?.length, 1);
    Ok(())
}
