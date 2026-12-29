//! Recover one completed reply after a lost acknowledgement. Run from the repo
//! with `cargo run -p nxrt-engine --example checkpoint_reply`.
//!
//! One trusted directory per conversation and model, one writer. The caller
//! already recorded the intent. This illustrates publication of the result.
use anyhow::{Result, ensure};
use nxrt_engine::{
    Engine, EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, NativeDecodeDevice,
    NativeStateFilePolicy, SessionVersion,
};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
};
use tempfile::NamedTempFile;

const HEADER_LIMIT: u64 = 4096;

// Sampling options and model are fixed in this example. Compare all variable
// inputs exactly. A service can store a digest of a canonical request instead.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Intent {
    operation: u64,
    base: u64,
    prompt: Vec<u32>,
}

#[derive(Serialize, Deserialize)]
struct Record {
    intent: Intent,
    reply: Vec<u32>,
    state_bytes: u64,
}

fn publish(
    engine: &mut Engine,
    completed: &SessionVersion,
    path: &Path,
    intent: Intent,
    reply: Vec<u32>,
) -> Result<()> {
    let directory = path.parent().unwrap();
    let (staged, _) = engine.write_session_checkpoint_at_version(
        completed,
        |state_bytes| {
            let header = serde_json::to_vec(&Record {
                intent,
                reply,
                state_bytes,
            })?;
            ensure!(
                (header.len() as u64) < HEADER_LIMIT,
                "oversized reply record"
            );
            let mut file = NamedTempFile::new_in(directory)?;
            file.write_all(&header)?;
            file.write_all(b"\n")?;
            Ok(file)
        },
        Default::default(),
    )?;
    staged.as_file().sync_all()?;
    staged.persist(path)?;
    #[cfg(unix)]
    File::open(directory)?.sync_all()?;
    Ok(())
}

fn recover(
    engine: &mut Engine,
    destination: &SessionVersion,
    path: &Path,
    expected: &Intent,
) -> Result<Vec<u32>> {
    let file = File::open(path)?;
    let bytes = file.metadata()?.len();
    let mut reader = BufReader::new(file);
    let mut header = Vec::new();
    reader
        .by_ref()
        .take(HEADER_LIMIT)
        .read_until(b'\n', &mut header)?;
    ensure!(
        header.last() == Some(&b'\n'),
        "incomplete or oversized header"
    );
    let saved: Record = serde_json::from_slice(&header)?;
    ensure!(saved.intent == *expected, "request conflict");
    ensure!(
        bytes.checked_sub(header.len() as u64) == Some(saved.state_bytes),
        "wrong checkpoint length"
    );
    engine.restore_session_checkpoint_at_version(destination, &mut reader, Default::default())?;
    Ok(saved.reply)
}

fn open(fixture: &str) -> Result<Engine> {
    Engine::from_dir(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(fixture),
        EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            native_state_files: NativeStateFilePolicy::Required,
            ..Default::default()
        },
    )
}

fn request(prompt: &[u32]) -> GenerateRequest {
    let mut request = GenerateRequest::new(GeneratePrompt::TokenIds(prompt.to_vec()));
    request.options.max_new_tokens = 1;
    request.options.greedy = true;
    request.options.temperature = 0.0;
    request.options.stop_on_eos = false;
    request
}

pub fn main() -> Result<()> {
    for (fixture, prompt) in [
        ("tiny-native-random-state", 0),
        ("onnx_genai_workflows/decoder", 1),
    ] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("committed");
        let intent = || Intent {
            operation: 42,
            base: 41,
            prompt: vec![prompt],
        };
        let mut source = open(fixture)?;
        let id = source.create_session()?;
        let reply = source
            .generate_in_session(id, request(&intent().prompt))?
            .token_ids
            .to_vec();
        let completed = source.session_version(id)?;
        publish(&mut source, &completed, &path, intent(), reply.clone())?;

        // Test oracle only. What would an uninterrupted worker return next?
        let next = source
            .generate_in_session(id, request(&[prompt]))?
            .token_ids
            .to_vec();
        let history = source.session_conversation(id)?;
        drop(source);

        // The client missed the reply. Reopen once, return the stored result
        // for the duplicate and only run inference for the next operation.
        let mut worker = open(fixture)?;
        let target = worker.create_session()?;
        let empty = worker.session_version(target)?;
        let replay = recover(&mut worker, &empty, &path, &intent())?;
        ensure!(replay == reply, "recovered a different reply");
        let resumed = worker.generate_in_session(target, request(&[prompt]))?;
        ensure!(
            &*resumed.token_ids == next.as_slice(),
            "continuation diverged"
        );
        // A synthetic workflow may emit a constant token. Check the actual
        // conversation as well, so an extra turn cannot pass unnoticed.
        ensure!(
            worker.session_conversation(target)? == history,
            "conversation diverged"
        );
        println!("{fixture} recovered {replay:?}, next {next:?}");
    }
    Ok(())
}

#[test]
fn rejects_conflicts_before_io_and_keeps_the_live_version_on_damage() -> Result<()> {
    use nxrt_engine::{SessionFileOptions, SessionVersionConflict};

    for (fixture, prompt) in [
        ("tiny-native-random-state", 0),
        ("onnx_genai_workflows/decoder", 1),
    ] {
        let mut engine = open(fixture)?;
        let id = engine.create_session()?;
        let old = engine.session_version(id)?;
        let reply = engine.generate_in_session(id, request(&[prompt]))?;
        let live = engine.session_version(id)?;
        let refuse = |_| -> Result<Vec<u8>> { panic!("writer opened before admission") };
        let Err(error) =
            engine.write_session_checkpoint_at_version(&old, refuse, Default::default())
        else {
            panic!("exported a stale version")
        };
        assert!(error.is::<SessionVersionConflict>());
        let mut limits = SessionFileOptions::default();
        limits.native.max_bytes = 0;
        limits.workflow.max_bytes = 0;
        assert!(
            engine
                .write_session_checkpoint_at_version(&live, refuse, limits)
                .is_err()
        );

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("committed");
        let intent = || Intent {
            operation: 1,
            base: 0,
            prompt: vec![prompt],
        };
        publish(
            &mut engine,
            &live,
            &path,
            intent(),
            reply.token_ids.to_vec(),
        )?;
        let mut other = intent();
        other.prompt.push(prompt);
        let conflict = recover(&mut engine, &live, &path, &other).unwrap_err();
        assert_eq!(conflict.to_string(), "request conflict");

        let mut bytes = std::fs::read(&path)?;
        let start = bytes.iter().position(|&b| b == b'\n').unwrap() + 1;
        let mut unread = &bytes[start..];
        let error = engine
            .restore_session_checkpoint_at_version(&old, &mut unread, Default::default())
            .unwrap_err();
        assert!(error.is::<SessionVersionConflict>());
        assert_eq!(unread.len(), bytes.len() - start);
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&path, bytes)?;
        assert!(recover(&mut engine, &live, &path, &intent()).is_err());
        engine.require_session_version(id, &live)?;
    }
    Ok(())
}
