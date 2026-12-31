//! Deterministic coordination fixture. No server, microphone, downloads or real model claims.
use anyhow::{Result, bail, ensure};
use nxrt_engine::{
    application::{
        ApplicationIo, InspectedModel, StreamOutcome, StreamRun, StreamRunner, TensorContract,
        TensorExecutor, TensorMap, TensorModel, TensorPacket, TensorRegistry,
        completion::{self, Completion},
        synthesis,
        transport::{self, Delivery, Limits, Rejected},
    },
    transcription::acoustic,
};
use nxrt_memory_api::{MemoryRole, Tier};
use nxrt_memory_governor::{HolderId, MemoryAuthority};
use nxrt_serving::{ResourceManager, Runtime};
use nxrt_session::Tensor;
use serde_json::json;
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};
#[derive(serde::Serialize)]
struct Output {
    source: String,
}
struct Reader(TensorModel, Output);
impl TensorContract for Output {
    const ID: &'static str = "org.example.readout";
    const VERSION: u32 = 3;
    fn inspect(ext: &nxrt_metadata::MetadataExtension, io: &ApplicationIo) -> anyhow::Result<Self> {
        let source: String =
            serde_json::from_value(ext.config.get("output").cloned().unwrap_or_default())?;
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
    fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> anyhow::Result<Vec<Tensor>> {
        anyhow::ensure!(outputs == ["readout"], "select readout");
        self.0.run(inputs, &[&self.1.source])
    }
}

fn save(root: &Path, doc: &serde_json::Value) -> Result<()> {
    fs::write(
        root.join("inference_metadata.json"),
        serde_json::to_vec(doc)?,
    )?;
    Ok(())
}
fn recognition(root: &Path) -> Result<()> {
    let mut doc = json!(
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
    let flow = &mut doc["pipeline"]["workflow"];
    flow["inputs"]["signal"]["contract"]["shape"] = json!([1, "samples"]);
    flow["outputs"]["scores"]["contract"]["shape"] = json!([1, "frames", 3]);
    doc["extensions"][acoustic::ID] = json!({"version":"1","requirement":"ignorable","config":{
        "pcm":"pixels","sample_rate":8000,"max_samples":15,"classes":3,"blank_id":0,
        "logits":"scores","tokens":"table.txt","word_marker":"_"
    }});

    doc["extensions"][Output::ID] =
        json!({"version":"3","requirement":"ignorable","config":{"output":"scores"}});
    fs::write(root.join("table.txt"), "blank 0\n_a 1\nb 2")?;
    save(root, &doc)
}
fn voice(root: &Path) -> Result<()> {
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
    let input = |name: &str| json!({"source":{"kind":"application","name":name},"role":{"kind":"opaque"},"contract":{"dtype":"int64","shape":[1,"seq"]}});
    let doc = json!({
      "schema_version":"v2",
      "extensions":{(synthesis::ID):{"version":"1","requirement":"ignorable","config":{
        "ids":"ids","mask":"valid","waveform":"pcm","sample_rate":22050,
        "alphabet":"ka","lowercase_ascii":true,"separators":" ,!","blank":4,
        "vocabulary":"symbols.json","max_utf8_bytes":256,"private_nodes":false
      }}},
      "pipeline":{"workflow":{
        "publication_mode":"commit_only",
        "inputs":{"ids":input("ids"),"valid":input("valid")},
        "outputs":{"pcm":{"role":"tensor","stage":"pre_adapter","family":{"kind":"materialized"},"contract":{"dtype":"float32","shape":[1,"seq"]}}},
        "components":{"speaker":{"implementation":{"kind":"onnx","artifact":"voice.onnx.textproto"}}},
        "steps":[{"kind":"invoke","component":"speaker","inputs":{"tokens":"ids","mask":"valid"},"outputs":{"wave":"result"}},
            {"kind":"emit","output":"pcm","value":"result","mode":"replace"}]
      }}
    });

    fs::write(root.join("symbols.json"), r#"{"k":0,"a":26," ":19}"#)?;
    save(root, &doc)
}
fn language(root: &Path) -> Result<()> {
    fs::write(
        root.join("bank.bin"),
        [0f32, 1., 0.]
            .repeat(3)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )?;
    fs::write(
        root.join("head.onnx.textproto"),
        r#"ir_version: 11
opset_import { version: 29 }
graph {
 name:"lookup"
 input {name:"X" type {tensor_type {elem_type:7 shape {dim {dim_value:1} dim {dim_param:"seq"}}}}}
 initializer {name:"bank" data_type:1 dims:3 dims:3 external_data {key:"location" value:"bank.bin"} external_data {key:"length" value:"36"} data_location:EXTERNAL}
 node {input:"bank" input:"X" output:"Y" op_type:"Gather"}
 output {name:"Y" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_param:"seq"} dim {dim_value:3}}}}}
}"#,
    )?;
    fs::write(
        root.join("text.json"),
        serde_json::to_vec(&json!({
            "version":"1.0","pre_tokenizer":{"type":"Whitespace"},
            "model":{"type":"WordLevel","vocab":{"a":0,"k":1,"?":2},"unk_token":"?"}
        }))?,
    )?;
    save(
        root,
        &json!({"schema_version":"v2","package":{"tokenizer":{"vocab_size":3}},
        "extensions":{(completion::ID):{"version":"1","requirement":"ignorable","config":{
          "ids":"ids","logits":"logits","max_rows":256,"feedback":"matching_zero",
          "tokenizer":"text.json","add_special":false,"parse_special":true
        }}},
        "pipeline":{"workflow":{"publication_mode":"commit_only",
          "inputs":{"ids":{"source":{"kind":"application","name":"ids"},"role":{"kind":"opaque"},"contract":{"dtype":"int64","shape":[1,"seq"]}}},
          "outputs":{"logits":{"role":"tensor","stage":"pre_adapter","family":{"kind":"materialized"},"contract":{"dtype":"float32","shape":[1,"seq",3]}}},
          "components":{"decoder":{"implementation":{"kind":"onnx","artifact":"head.onnx.textproto"}}},
          "steps":[{"kind":"invoke","component":"decoder","inputs":{"X":"ids"},"outputs":{"Y":"result"}},
              {"kind":"emit","output":"logits","value":"result","mode":"replace"}]
        }}}),
    )
}

fn prompt(text: &str) -> Completion {
    Completion {
        prompt: text.into(),
        max_prompt_tokens: 128.try_into().unwrap(),
        max_new_tokens: 4.try_into().unwrap(),
        output: Limits {
            items: 1.try_into().unwrap(),
            bytes: 1024.try_into().unwrap(),
        },
    }
}
fn next<R: nxrt_engine::application::StreamRequest>(
    run: &mut StreamRun<R>,
) -> Delivery<R::Output, R::Outcome> {
    loop {
        let epoch = run.control.epoch();
        match run.output.try_next() {
            Delivery::Pending => run.control.wait(epoch),
            ready => return ready,
        }
    }
}
fn collect(mut run: StreamRun<Completion>) -> Result<Vec<String>> {
    let mut snapshots = Vec::new();
    loop {
        match next(&mut run) {
            Delivery::Publication(step) => snapshots.push(step.text.clone()),
            Delivery::Terminal(outcome) => {
                ensure!(
                    matches!(*outcome, StreamOutcome::Completed),
                    "completion failed: {outcome:?}"
                );
                ensure!(
                    run.control.metrics().output.peak_items == 1,
                    "output credit exceeded"
                );
                return Ok(snapshots);
            }
            Delivery::Pending => unreachable!(),
            Delivery::End => bail!("completion ended without an outcome"),
        }
    }
}

// Only the app decides when a phrase becomes audible. The terminal cut
// counts committed phrases, including any heard before interruption.
async fn interrupt(
    host: &Runtime,
    registry: &TensorRegistry,
    samples: &Tensor,
    reply: &str,
    after_commit: bool,
) -> Result<()> {
    use nxrt_engine::{application::Preview, pipeline::TurnTransactionOutcome};
    // A transactional output workflow makes the commit boundary observable
    // independently of the finite synthesizer's own completion.
    let root = tempfile::tempdir()?;
    let shape = &samples.shape;
    let dims = shape
        .iter()
        .map(|n| format!("dim {{dim_value:{n}}}"))
        .collect::<String>();
    fs::write(
        root.path().join("publish.onnx.textproto"),
        format!(
            r#"ir_version:11
opset_import {{version:29}}
graph {{
 name:"publish"
 input {{name:"X" type {{tensor_type {{elem_type:1 shape {{{dims}}}}}}}}}
 node {{input:"X" output:"Y" op_type:"Identity"}}
 output {{name:"Y" type {{tensor_type {{elem_type:1 shape {{{dims}}}}}}}}}
}}"#
        ),
    )?;
    save(
        root.path(),
        &json!({"schema_version":"v2","pipeline":{"workflow":{
            "publication_mode":"provisional_revisions",
            "inputs":{"signal":{"source":{"kind":"application","name":"pcm"},"role":{"kind":"opaque"},"contract":{"dtype":"float32","shape":shape}}},
            "outputs":{"draft":{"role":"tensor","stage":"pre_adapter","family":{"kind":"revisions","version":"1"},"contract":{"dtype":"float32","shape":shape}}},
            "components":{"publication":{"implementation":{"kind":"onnx","artifact":"publish.onnx.textproto"}}},
            "steps":[{"kind":"invoke","component":"publication","inputs":{"X":"signal"},"outputs":{"Y":"result"}},
            {"kind":"emit","output":"draft","value":"result","mode":"append"}]
        }}}),
    )?;
    let publication = host
        .inspect_package(root.path(), registry)?
        .resolve(None, ("nxrt.publications", 1))?
        .preview()
        .await?;
    let limits = Limits {
        items: 1.try_into()?,
        bytes: samples.as_bytes().len().try_into()?,
    };
    let mut sink = transport::open::<(), TensorPacket, usize>(limits, limits, 0);
    let mut history = vec!["earlier turn"];
    let mut heard = Vec::new();
    let packet = || TensorPacket::copy(samples);
    let mut run = publication
        .start(Preview {
            inputs: vec![("pcm".into(), packet()?)],
            queue: limits,
            journal: Limits {
                items: 2.try_into()?,
                ..limits
            },
        })
        .await?;
    let Delivery::Publication(first) = next(&mut run) else {
        bail!("missing provisional sound")
    };
    let tx = first.transaction;
    let staged = sink
        .worker
        .stage(TensorPacket::copy(
            first
                .payload
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing samples"))?,
        )?)
        .map_err(|_| anyhow::anyhow!("audio refused"))?;
    if after_commit {
        drop(first);
        ensure!(
            matches!(next(&mut run),Delivery::Publication(end) if end.transaction==tx),
            "missing finalization"
        );
        let Delivery::Terminal(outcome) = next(&mut run) else {
            bail!("missing commit")
        };
        run.control.cancel();
        ensure!(
            matches!(outcome.resolution,Some(TurnTransactionOutcome::Committed{transaction,..}) if transaction==tx),
            "lost winning commit"
        );
        history.push(reply);
        staged.committed();
        let Delivery::Publication(chunk) = sink.reader.try_next() else {
            bail!("missing committed sound")
        };
        heard.extend_from_slice(chunk.tensor().as_bytes());
        ensure!(
            matches!(
                sink.worker.try_publish(packet()?),
                Err(Rejected::WouldBlock(_))
            ),
            "held audio lost credit"
        );
        sink.control.cancel();
        drop(chunk);
    } else {
        sink.control.cancel();
        run.control.cancel();
        let Delivery::Terminal(outcome) = next(&mut run) else {
            bail!("missing abort")
        };
        ensure!(
            matches!(outcome.resolution,Some(TurnTransactionOutcome::AbortToBaseline{transaction,..}) if transaction==tx),
            "did not roll back uncommitted audio"
        );
        drop(first);
        drop(staged);
    }
    ensure!(
        matches!(sink.worker.try_publish(packet()?), Err(Rejected::Closed(_))),
        "accepted audio after interruption"
    );
    sink.worker.complete(history.len());
    ensure!(
        matches!(sink.reader.try_next(),Delivery::Terminal(cut) if *cut==1+usize::from(after_commit)),
        "wrong committed cut"
    );
    ensure!(
        matches!(sink.reader.try_next(), Delivery::End),
        "audio replayed"
    );
    ensure!(
        history[0] == "earlier turn"
            && heard.as_slice()
                == if after_commit {
                    samples.as_bytes()
                } else {
                    &[]
                },
        "wrong playback history"
    );
    println!(
        "interrupt after commit={after_commit}, heard bytes={}, sink {:?}",
        heard.len(),
        sink.control.metrics().output
    );
    Ok(())
}

pub async fn exercise() -> Result<()> {
    let speech = tempfile::tempdir()?;
    let text = tempfile::tempdir()?;
    let audio = tempfile::tempdir()?;
    recognition(speech.path())?;
    language(text.path())?;
    voice(audio.path())?;
    let clip = Tensor::from_f32(&[1, 3], &[0., 1., 0.])?;
    let inspect = |path: &Path| InspectedModel::inspect(path, Default::default());
    let transcript = inspect(speech.path())?
        .prepare_acoustic()?
        .transcribe(&clip, 8000)?;
    ensure!(
        transcript == "a",
        "unexpected fixture transcript {transcript:?}"
    );
    let inspected = inspect(text.path())?;
    let mut direct =
        StreamRunner::<Completion>::prepare(move || inspected.prepare_completion(), None)?;
    let reference = collect(direct.start(prompt(&transcript))?)?;
    direct.close();
    let reply = reference
        .last()
        .ok_or_else(|| anyhow::anyhow!("no text produced"))?;
    let expected = inspect(audio.path())?
        .prepare_synthesis()?
        .synthesize(reply)?;
    let mut registry = TensorRegistry::default();
    registry.register::<Output>()?;
    const MIB: u64 = 1024 * 1024;
    let resources = ResourceManager::host_memory(600 * MIB)?;
    let host = Runtime::builder()
        .resources(resources.clone())
        .build()
        .await?;
    let choose = |path: &Path, id: &str| {
        host.inspect_package(path, &registry)?
            .resolve(None, (id, 1))
    };
    let peer = Runtime::builder()
        .resources(resources.clone())
        .build()
        .await?;
    let separate = Runtime::builder().memory_limit(600 * MIB).build().await?;
    let ledger = resources.host_ledger()?;
    let before = ledger.used(Tier::Host);
    ensure!(
        choose(speech.path(), acoustic::ID)?.speech().await.is_err(),
        "finite entry granted live speech"
    );
    ensure!(
        host.inspect_package(speech.path(), &registry)?
            .resolve(None, (Output::ID, 4))
            .is_err(),
        "unknown version resolved"
    );
    ensure!(
        ledger.used(Tier::Host) == before,
        "failed preparation leaked storage"
    );
    let mut config = Default::default();
    resources.bind(&mut config)?;
    let direct_model = InspectedModel::inspect(text.path(), config)?.prepare_completion()?;
    ensure!(
        ledger.used(Tier::Host) > before,
        "direct preparation escaped budget"
    );
    drop(direct_model);
    let all = ledger.try_acquire(
        Tier::Host,
        600 * MIB,
        MemoryRole::Weights,
        HolderId::new(77),
    )?;
    ensure!(
        choose(text.path(), completion::ID)?
            .completion()
            .await
            .is_err(),
        "load ignored exhaustion"
    );
    drop(all);
    ensure!(
        ledger.used(Tier::Host) == before,
        "direct model retained a grant"
    );
    let asr = choose(speech.path(), acoustic::ID)?.finite().await?;
    let lm = choose(text.path(), completion::ID)?.completion().await?;
    let tts = choose(audio.path(), synthesis::ID)?.finite().await?;
    let started = Instant::now();
    let heard = asr.transcribe(TensorPacket::copy(&clip)?, 8000).await?;
    let first_transcript = started.elapsed();
    ensure!(heard == transcript, "ASR parity failed");
    let run = lm.start(prompt(&heard)).await?;
    let metrics = run.control.clone();
    let generated = collect(run)?;
    ensure!(reference == generated, "text parity failed");
    let wave = tts.synthesize(generated.last().unwrap().clone()).await?;
    ensure!(
        expected.sample_rate == wave.sample_rate
            && expected.samples.as_bytes() == wave.samples.as_bytes(),
        "audio parity failed"
    );
    println!(
        "first transcript {first_transcript:?}, first token {:?} from decoder start, first audio {:?}",
        metrics.metrics().first_publication,
        started.elapsed()
    );

    interrupt(&host, &registry, &wave.samples, reply, false).await?;
    interrupt(&host, &registry, &wave.samples, reply, true).await?;
    let custom = host
        .inspect_package(speech.path(), &registry)?
        .resolve(None, (Output::ID, 3))?
        .finite()
        .await?;
    let values = custom
        .run(
            vec![("pixels".into(), TensorPacket::copy(&clip)?)],
            vec!["readout".into()],
        )
        .await?;
    ensure!(
        values[0].tensor().to_vec_f32() == [0., 1., 0.],
        "custom output mismatch"
    );
    custom.unload().await?;

    let retained = ledger.used(Tier::Host);
    let reserve = |id| {
        ledger.try_acquire(
            Tier::Host,
            400 * MIB,
            MemoryRole::Workspace { step_scoped: true },
            HolderId::new(id),
        )
    };
    let work = reserve(1)?;
    let competitor = |rt: &Runtime| {
        rt.resources()
            .host_ledger()?
            .try_acquire(
                Tier::Host,
                400 * MIB,
                MemoryRole::Activation,
                HolderId::new(9),
            )
            .map_err(anyhow::Error::from)
    };
    ensure!(competitor(&peer).is_err(), "peer bypassed budget");
    drop(competitor(&separate)?);
    ensure!(
        reserve(2).is_err(),
        "second workspace bypassed shared budget"
    );
    println!(
        "host retained={retained}, admitted={}, second workspace refused",
        ledger.used(Tier::Host)
    );
    // Background work sleeps outside the allocator until foreground
    // releases its workspace. The deadline bounds an abandoned grant.
    let ticket = peer.resources().host_ledger()?.request(
        Tier::Host,
        400 * MIB,
        MemoryRole::Workspace { step_scoped: true },
        HolderId::new(3),
    );
    let queued = tokio::task::spawn_blocking(move || {
        ticket.acquire(Instant::now() + Duration::from_secs(10))
    });
    ensure!(
        asr.transcribe(TensorPacket::copy(&clip)?, 8000).await? == heard,
        "foreground failed under pressure"
    );
    ensure!(
        !queued.is_finished(),
        "forecast funded work without a release"
    );
    drop(work);
    let resumed = queued.await??;
    ensure!(
        collect(lm.start(prompt(&heard)).await?)? == reference,
        "background made no progress after release"
    );
    drop(resumed);
    println!("background workspace queued, resumed and released");
    drop(competitor(&peer)?);
    drop(reserve(2)?);
    ensure!(
        ledger.used(Tier::Host) == retained,
        "failed to restore headroom"
    );
    println!(
        "host peak={}, returned={}",
        ledger.ledger().peak(Tier::Host),
        ledger.ledger().returned(Tier::Host)
    );
    let idle = choose(speech.path(), "nxrt.tensor")?.tensor_map().await?;
    let limits = Limits {
        items: 1.try_into()?,
        bytes: 64.try_into()?,
    };
    let request = || TensorMap {
        input: "pixels".into(),
        output: "scores".into(),
        incoming: limits,
        outgoing: limits,
    };
    let mut pending = idle.start(request()).await?;
    let mut stalled = lm.start(prompt(&"a ".repeat(100))).await?;
    let Delivery::Publication(held) = next(&mut stalled) else {
        bail!("no initial token")
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    pending
        .input
        .try_send(TensorPacket::copy(&clip)?)
        .map_err(|_| anyhow::anyhow!("unexpected input refusal"))?;
    let Delivery::Publication(frame) = next(&mut pending) else {
        bail!("no foreground frame")
    };
    ensure!(
        Instant::now() < deadline && frame.tensor().to_vec_f32() == [0., 1., 0.],
        "foreground missed deadline"
    );
    drop(frame);
    let cancel = Instant::now();
    stalled.control.cancel();
    drop(held);
    ensure!(
        matches!(next(&mut stalled),Delivery::Terminal(outcome) if matches!(*outcome,StreamOutcome::Cancelled)),
        "cancellation failed"
    );
    println!(
        "missed deadlines=0, cancellation {:?}, output {:?}",
        cancel.elapsed(),
        stalled.control.metrics().output
    );
    ensure!(
        collect(lm.start(prompt(&heard)).await?)? == reference,
        "abandoned reader affected next run"
    );
    let stale = asr.clone();
    asr.unload().await?;
    let reloaded = choose(speech.path(), acoustic::ID)?.finite().await?;
    ensure!(
        stale
            .transcribe(TensorPacket::copy(&clip)?, 8000)
            .await
            .is_err(),
        "stale handle worked"
    );
    ensure!(
        reloaded
            .transcribe(TensorPacket::copy(&clip)?, 8000)
            .await?
            == heard,
        "reload failed"
    );
    let other = peer
        .inspect_package(text.path(), &registry)?
        .resolve(None, (completion::ID, 1))?
        .completion()
        .await?;
    let independent = separate
        .inspect_package(text.path(), &registry)?
        .resolve(None, (completion::ID, 1))?
        .completion()
        .await?;
    let forgotten = lm.start(prompt(&heard)).await?;
    let abandoned = forgotten.control.clone();
    drop(forgotten);
    while abandoned.outcome().is_none() {
        let epoch = abandoned.epoch();
        if abandoned.outcome().is_none() {
            abandoned.wait(epoch);
        }
    }
    ensure!(
        collect(lm.start(prompt(&heard)).await?)? == reference,
        "abandoned reader starved the worker"
    );
    for rt in [&peer, &separate] {
        let local_asr = rt
            .inspect_package(speech.path(), &registry)?
            .resolve(None, (acoustic::ID, 1))?
            .finite()
            .await?;
        let local_voice = rt
            .inspect_package(audio.path(), &registry)?
            .resolve(None, (synthesis::ID, 1))?
            .finite()
            .await?;
        let input = local_asr
            .transcribe(TensorPacket::copy(&clip)?, 8000)
            .await?;
        let decoder = rt
            .inspect_package(text.path(), &registry)?
            .resolve(None, (completion::ID, 1))?
            .completion()
            .await?;
        let words = collect(decoder.start(prompt(&input)).await?)?;
        ensure!(
            input == heard && words == reference,
            "cross-host turn changed"
        );
        let speech = local_voice
            .synthesize(words.last().unwrap().clone())
            .await?;
        ensure!(
            speech.samples.as_bytes() == wave.samples.as_bytes(),
            "independent playback mismatch"
        );
        interrupt(rt, &registry, &speech.samples, reply, false).await?;
        interrupt(rt, &registry, &speech.samples, reply, true).await?;
    }
    host.shutdown().await?;
    for model in [other, independent] {
        ensure!(
            collect(model.start(prompt(&heard)).await?)? == reference,
            "another host inherited state or shutdown"
        );
    }
    peer.shutdown().await?;
    separate.shutdown().await?;
    ensure!(
        ledger.used(Tier::Host) == 0 && separate.resources().host_ledger()?.used(Tier::Host) == 0,
        "shutdown leaked a lease"
    );
    ensure!(
        matches!(next(&mut pending), Delivery::Terminal(_)),
        "shutdown left a run open"
    );
    println!("host after drain={}", ledger.used(Tier::Host));
    Ok(())
}
