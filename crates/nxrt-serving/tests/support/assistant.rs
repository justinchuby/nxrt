//! Deterministic coordination fixture. No server, microphone, downloads or real model claims.
use anyhow::{Result, bail, ensure};
use nxrt_engine::{
    application::{
        ApplicationIo, InspectedModel, StreamOutcome, StreamRun, StreamRunner, TensorContract,
        TensorExecutor, TensorMap, TensorModel, TensorPacket, TensorRegistry, TokenPrompt,
        TokenRendering, TokenStream, synthesis,
        transport::{self, Delivery, Limits, Rejected},
    },
    transcription::acoustic,
};
use nxrt_memory_api::{MemoryRole, Tier};
use nxrt_memory_governor::HolderId;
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
struct Reader(TensorModel, Output, [f32; 3]);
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
        Ok(Box::new(Reader(model, self, [0.; 3])))
    }
}
impl TensorExecutor for Reader {
    fn run(&mut self, inputs: &[(&str, &Tensor)], outputs: &[&str]) -> anyhow::Result<Vec<Tensor>> {
        anyhow::ensure!(outputs == ["readout"], "select readout");
        // Persist an application-defined recurrent input on this worker only.
        let mut state = self.2;
        ensure!(
            inputs.len() == 1 && inputs[0].0 == "pixels",
            "provide one history delta"
        );
        let delta = inputs[0].1.to_vec_f32();
        ensure!(delta.len() == 3, "expected three history fields");
        for (value, change) in state.iter_mut().zip(delta) {
            *value += change;
        }
        let next = Tensor::from_f32(&[1, 3], &state)?;
        let result = self.0.run(&[("pixels", &next)], &[&self.1.source])?;
        self.2 = state;
        Ok(result)
    }
}

use nxrt_serving::host::PreparedModel;
async fn advance(history: &PreparedModel, delta: [f32; 3]) -> Result<Vec<f32>> {
    let input = Tensor::from_f32(&[1, 3], &delta)?;
    let values = history
        .run(
            vec![("pixels".into(), TensorPacket::copy(&input)?)],
            vec!["readout".into()],
        )
        .await?;
    Ok(values[0].tensor().to_vec_f32())
}

fn save(root: &Path, doc: &serde_json::Value) -> Result<()> {
    fs::write(
        root.join("inference_metadata.json"),
        serde_json::to_vec(doc)?,
    )?;
    Ok(())
}
fn recognition(root: &Path) -> Result<()> {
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
            "pcm":"pixels","sample_rate":8000,"max_samples":15,"classes":3,"blank_id":0,
            "logits":"scores","tokens":"table.txt","word_marker":"_"
        }}}
    });
    doc["interfaces"]["history"] = json!({
        "program":"recognize","contract":"org.example.readout@3","parameters":{"output":"scores"}
    });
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
    let input = json!({"dtype":"int64","shape":[1,"seq"]});
    let doc = json!({
      "schema_version":"v3","default":"main",
      "components":{"speaker":{"graph":"voice.onnx.textproto"}},
      "interfaces":{"voice":{"program":"main","contract":"pkg.nxrt.synthesis.characters@1","parameters":{
        "ids":"ids","mask":"valid","waveform":"pcm","sample_rate":22050,
        "alphabet":"ka","lowercase_ascii":true,"separators":" ,!","blank":4,
        "vocabulary":"symbols.json","max_utf8_bytes":256
      }}},
      "programs":{"main":{
        "inputs":{"ids":input,"valid":input},
        "outputs":{"pcm":{"dtype":"float32","shape":[1,"seq"]}},
        "body":[{"invoke":{"component":"speaker","inputs":{"tokens":"ids","mask":"valid"},"outputs":{"wave":"result"}}},
            {"emit":{"output":"pcm","value":"result"}}]
      }}
    });

    fs::write(root.join("symbols.json"), r#"{"k":0,"a":26," ":19}"#)?;
    save(root, &doc)
}
fn language_assets(root: &Path) -> Result<()> {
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
    Ok(())
}

fn language(root: &Path) -> Result<()> {
    language_assets(root)?;
    fs::write(
        root.join("inference_metadata.yaml"),
        r#"
schema_version: v3
default: step
components:
  head: {graph: head.onnx.textproto}
programs:
  step:
    inputs:
      ids: {dtype: int64, shape: [1, seq]}
    outputs:
      logits: {dtype: float32, shape: [1, seq, 3]}
    body:
      - invoke: {component: head, inputs: {X: ids}, outputs: {Y: scores}}
      - emit: {value: scores, output: logits}
interfaces:
  reply:
    program: step
    contract: pkg.nxrt.text.generate@1
    parameters:
      tokenizer: text.json
      add_special: false
      parse_special: true
      ids: ids
      logits: logits
      feedback: matching_zero
      vocab_size: 3
      max_rows: 256
      stop_ids: []
      sampling: {select: greedy}
"#,
    )?;
    Ok(())
}

fn prompt(text: &str) -> TokenStream {
    TokenStream {
        interface: "reply".into(),
        rendering: TokenRendering::WithPrompt,
        selection: Default::default(),
        prompt: TokenPrompt::Text {
            prompt: text.into(),
            max_tokens: 128.try_into().unwrap(),
        },
        limit: 4,
        step: None,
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
fn collect(mut run: StreamRun<TokenStream>) -> Result<Vec<String>> {
    let mut snapshots = Vec::new();
    loop {
        match next(&mut run) {
            Delivery::Publication(step) => snapshots.push(
                step.text
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("missing story snapshot"))?
                    .to_owned(),
            ),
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
    history: &PreparedModel,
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
    let prior = advance(history, [0.; 3]).await?;
    ensure!(prior[1] > 0., "missing prior turn");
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
        advance(history, [0., 1., samples.as_bytes().len() as f32]).await?;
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
    let retained = advance(history, [0.; 3]).await?;
    let cut = prior[1] as usize + usize::from(after_commit);
    ensure!(
        retained == [prior[0], cut as f32, prior[2] + heard.len() as f32],
        "wrong worker history after interruption"
    );
    sink.worker.complete(retained[1] as usize);
    ensure!(
        matches!(sink.reader.try_next(),Delivery::Terminal(actual) if *actual==cut),
        "wrong committed cut"
    );
    ensure!(
        matches!(sink.reader.try_next(), Delivery::End),
        "audio replayed"
    );
    ensure!(
        heard.as_slice()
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
    let inspected = inspect(text.path())?.resolve(None, None)?;
    let mut direct = StreamRunner::prepare(move || inspected.prepare_finite(), None)?;
    let reference = collect(direct.start_tokens(prompt(&transcript))?)?;
    let sample = || {
        let mut call = prompt(&transcript);
        call.selection.sampling = Some(
            json!({"select":"categorical","seed":42,"stages":[{"top_k":3},{"temperature":4.0}]}),
        );
        call
    };
    let sampled = collect(direct.start_tokens(sample())?)?;
    ensure!(
        sampled != reference && sampled == collect(direct.start_tokens(sample())?)?,
        "seeded sampling did not replay independently"
    );
    ensure!(
        sampled == ["a a", "a a k", "a a k a", "a a k a k"],
        "unexpected seeded snapshots {sampled:?}"
    );
    let mut invalid = prompt(&transcript);
    invalid.selection.sampling = Some(json!({"select":"greedy","stages":[{"top_k":2}]}));
    ensure!(
        direct.start_tokens(invalid).is_err(),
        "invalid selection accepted"
    );
    ensure!(
        collect(direct.start_tokens(prompt(&transcript))?)? == reference,
        "sampling leaked into default request"
    );
    let long_prompt = "a ".repeat(100);
    let long_reference = collect(direct.start_tokens(prompt(&long_prompt))?)?;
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
    let direct_model = InspectedModel::inspect(text.path(), config)?
        .resolve(None, None)?
        .prepare_finite()?;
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
        choose(text.path(), "nxrt.tensor")?.finite().await.is_err(),
        "load ignored exhaustion"
    );
    drop(all);
    ensure!(
        ledger.used(Tier::Host) == before,
        "direct model retained a grant"
    );
    let asr = choose(speech.path(), acoustic::ID)?.finite().await?;
    let lm = choose(text.path(), "nxrt.tensor")?.finite().await?;
    let tts = choose(audio.path(), synthesis::ID)?.finite().await?;
    let started = Instant::now();
    let heard = asr.transcribe(TensorPacket::copy(&clip)?, 8000).await?;
    let first_transcript = started.elapsed();
    ensure!(heard == transcript, "ASR parity failed");
    let run = lm.start_tokens(prompt(&heard)).await?;
    let metrics = run.control.clone();
    let generated = collect(run)?;
    ensure!(reference == generated, "text parity failed");
    ensure!(
        collect(lm.start_tokens(sample()).await?)? == sampled,
        "hosted seeded generation diverged"
    );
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

    let history_for = |rt: &Runtime| -> Result<_> {
        rt.inspect_package(speech.path(), &registry)?
            .resolve(None, (Output::ID, 3))
    };
    let alice = history_for(&host)?.finite().await?;
    let bob = history_for(&host)?.finite().await?;
    let shared = history_for(&peer)?.finite().await?;
    let isolated = history_for(&separate)?.finite().await?;
    for (owner, id) in [(&alice, 11.), (&bob, 22.), (&shared, 33.), (&isolated, 44.)] {
        ensure!(
            advance(owner, [id, 1., 0.]).await? == [id, 1., 0.],
            "history leaked at prepare"
        );
    }
    interrupt(&host, &registry, &wave.samples, &alice, false).await?;
    interrupt(&host, &registry, &wave.samples, &alice, true).await?;
    ensure!(
        advance(&alice, [0.; 3]).await? == [11., 2., wave.samples.as_bytes().len() as f32],
        "wrong committed assistant state"
    );
    ensure!(
        advance(&bob, [0.; 3]).await? == [22., 1., 0.],
        "other user inherited Alice's history"
    );
    alice.unload().await?;
    let fresh = history_for(&host)?.finite().await?;
    ensure!(
        advance(&alice, [0., 1., 99.]).await.is_err(),
        "late update accepted"
    );
    ensure!(
        advance(&fresh, [0.; 3]).await? == [0.; 3],
        "stale generation mutated fresh state"
    );
    fresh.unload().await?;
    bob.unload().await?;

    let retained = ledger.used(Tier::Host);
    // Exercise the physical CPU scratch allocator, including idle retention.
    let pool = resources.host_workspace_pool()?;
    let second = peer.resources().host_workspace_pool()?;
    let scratch = || {
        nxrt_memory_governor::TightWorkspaceRequest::new(
            400 * MIB,
            64,
            MemoryRole::Workspace { step_scoped: true },
        )
    };
    let work = pool.checkout_tight(scratch()?)?;
    ensure!(
        work.len() as u64 == 400 * MIB && ledger.used(Tier::Host) >= retained + 400 * MIB,
        "missing workspace charge"
    );
    ensure!(
        second.checkout_tight(scratch()?).is_err(),
        "competing physical workspace bypassed budget"
    );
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
    let background = peer.request_workspace(400 * MIB, 1)?;
    let foreground = host.request_workspace(400 * MIB, 9)?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let queued = tokio::task::spawn_blocking(move || background.acquire(deadline));
    // Pressure from the failed checkout can evict other idle storage.
    let active = ledger.used(Tier::Host);
    ensure!(active >= 400 * MIB, "lost active workspace");
    let baseline = active - 400 * MIB;
    pool.recycle_completed(work)?;
    ensure!(
        ledger.used(Tier::Host) == active && !queued.is_finished(),
        "idle charge changed from {active} to {}, queued finished={}",
        ledger.used(Tier::Host),
        queued.is_finished()
    );
    println!(
        "host retained={retained}, scratch refused, idle charge={}",
        ledger.used(Tier::Host) - baseline
    );
    ensure!(
        pool.trim_idle(u64::MAX)? >= 400 * MIB,
        "scratch not reclaimed"
    );
    println!(
        "after trim used={} queued={}",
        ledger.used(Tier::Host),
        queued.is_finished()
    );
    let urgent = tokio::task::spawn_blocking(move || foreground.acquire(deadline)).await??;
    ensure!(
        competitor(&peer).is_err() && !queued.is_finished(),
        "priority grant lost its charge"
    );
    ensure!(
        asr.transcribe(TensorPacket::copy(&clip)?, 8000).await? == heard,
        "foreground failed under pressure"
    );
    ensure!(
        !queued.is_finished(),
        "forecast funded work without a release"
    );
    drop(urgent);
    let resumed = queued.await??;
    ensure!(
        collect(lm.start_tokens(prompt(&heard)).await?)? == reference,
        "background made no progress after release"
    );
    drop(resumed);
    println!("background workspace queued, resumed and released");
    drop(competitor(&peer)?);
    second.recycle_completed(second.checkout_tight(scratch()?)?)?;
    ensure!(
        second.trim_idle(u64::MAX)? >= 400 * MIB,
        "recovered workspace leaked"
    );
    ensure!(
        ledger.used(Tier::Host) <= retained && ledger.available(Tier::Host) >= 400 * MIB,
        "failed to restore headroom: retained={retained}, current={}",
        ledger.used(Tier::Host)
    );
    println!(
        "host peak={}, returned={}",
        ledger.peak(Tier::Host),
        ledger.returned(Tier::Host)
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
    let mut stalled = lm.start_tokens(prompt(&long_prompt)).await?;
    // Supply live input immediately, before reading any decoder output.
    let mut missed = 0;
    let mut held = None;
    for boundary in 0..3 {
        let deadline = Instant::now() + Duration::from_secs(5);
        pending
            .input
            .try_send(TensorPacket::copy(&clip)?)
            .map_err(|_| anyhow::anyhow!("unexpected input refusal"))?;
        let Delivery::Publication(frame) = next(&mut pending) else {
            bail!("no foreground frame")
        };
        ensure!(
            frame.tensor().to_vec_f32() == [0., 1., 0.],
            "foreground result mismatch"
        );
        drop(frame);
        ensure!(
            asr.transcribe(TensorPacket::copy(&clip)?, 8000).await? == heard,
            "ASR stalled during decode"
        );
        missed += usize::from(Instant::now() > deadline);
        if boundary != 1 {
            drop(held.take());
            let Delivery::Publication(token) = next(&mut stalled) else {
                bail!("background starved")
            };
            ensure!(
                token.consumed == 100 + usize::from(boundary > 0)
                    && token.text.as_deref()
                        == long_reference
                            .get(usize::from(boundary > 0))
                            .map(String::as_str),
                "wrong decoder continuation"
            );
            held = Some(token);
        }
        let metrics = stalled.control.metrics().output;
        ensure!(
            metrics.peak_items == 1
                && metrics.peak_bytes <= 1024
                && metrics.accepted == 1 + u64::from(boundary == 2),
            "held token lost credit"
        );
    }
    let cancel = Instant::now();
    stalled.control.cancel();
    drop(held);
    ensure!(
        matches!(next(&mut stalled),Delivery::Terminal(outcome) if matches!(*outcome,StreamOutcome::Cancelled)),
        "cancellation failed"
    );
    println!(
        "missed deadlines={missed}/3, cancellation {:?}, output {:?}",
        cancel.elapsed(),
        stalled.control.metrics().output
    );
    ensure!(missed == 0, "foreground missed {missed} deadlines");
    ensure!(
        collect(lm.start_tokens(prompt(&heard)).await?)? == reference,
        "abandoned reader affected next run"
    );
    // Leave an old publication in the reader across unload and reload.
    let old = choose(speech.path(), "nxrt.tensor")?.tensor_map().await?;
    let mut late = old.start(request()).await?;
    late.input
        .try_send(TensorPacket::copy(&clip)?)
        .map_err(|_| anyhow::anyhow!("late input refused"))?;
    let Delivery::Publication(old_frame) = next(&mut late) else {
        bail!("missing old generation")
    };
    old.unload().await?;
    let replacement = choose(speech.path(), "nxrt.tensor")?.tensor_map().await?;
    let mut fresh_run = replacement.start(request()).await?;
    drop(old_frame);
    ensure!(
        matches!(next(&mut late), Delivery::Terminal(_))
            && matches!(fresh_run.output.try_next(), Delivery::Pending),
        "stale delivery crossed generations"
    );
    let distinct = Tensor::from_f32(&[1, 3], &[0., 0., 1.])?;
    fresh_run
        .input
        .try_send(TensorPacket::copy(&distinct)?)
        .map_err(|_| anyhow::anyhow!("fresh input refused"))?;
    ensure!(
        matches!(next(&mut fresh_run),Delivery::Publication(frame) if frame.tensor().to_vec_f32()==[0.,0.,1.]),
        "wrong fresh generation output"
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
        .resolve(None, ("nxrt.tensor", 1))?
        .finite()
        .await?;
    let independent = separate
        .inspect_package(text.path(), &registry)?
        .resolve(None, ("nxrt.tensor", 1))?
        .finite()
        .await?;
    let forgotten = lm.start_tokens(prompt(&heard)).await?;
    let abandoned = forgotten.control.clone();
    drop(forgotten);
    while abandoned.outcome().is_none() {
        let epoch = abandoned.epoch();
        if abandoned.outcome().is_none() {
            abandoned.wait(epoch);
        }
    }
    ensure!(
        collect(lm.start_tokens(prompt(&heard)).await?)? == reference,
        "abandoned reader starved the worker"
    );
    for (rt, owner, id) in [(&peer, &shared, 33.), (&separate, &isolated, 44.)] {
        ensure!(
            advance(owner, [0.; 3]).await? == [id, 1., 0.],
            "cross-host state leak"
        );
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
            .resolve(None, ("nxrt.tensor", 1))?
            .finite()
            .await?;
        let words = collect(decoder.start_tokens(prompt(&input)).await?)?;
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
        interrupt(rt, &registry, &speech.samples, owner, false).await?;
        interrupt(rt, &registry, &speech.samples, owner, true).await?;
    }
    let unclaimed = host.request_workspace(400 * MIB, 1)?;
    let survivor = peer.request_workspace(400 * MIB, 1)?;
    host.shutdown().await?;
    ensure!(
        host.request_workspace(1, 1).is_err() && !unclaimed.cancel(),
        "shutdown retained ticket or allowed new admission"
    );
    let grant = tokio::task::spawn_blocking(move || {
        survivor.acquire(Instant::now() + Duration::from_secs(5))
    })
    .await??;
    drop(grant);
    for model in [other, independent] {
        ensure!(
            collect(model.start_tokens(prompt(&heard)).await?)? == reference,
            "another host inherited state or shutdown"
        );
    }
    peer.shutdown().await?;
    separate.shutdown().await?;
    // The caller still owns the returned PCM, including its allocation.
    ensure!(
        wave.samples.as_bytes() == expected.samples.as_bytes(),
        "shutdown invalidated returned audio"
    );
    drop(wave);
    ensure!(
        ledger.used(Tier::Host) == 0 && separate.resources().host_ledger()?.used(Tier::Host) == 0,
        "shutdown leaked a lease: shared={}, isolated={}",
        ledger.used(Tier::Host),
        separate.resources().host_ledger()?.used(Tier::Host)
    );
    ensure!(
        matches!(next(&mut pending), Delivery::Terminal(_)),
        "shutdown left a run open"
    );
    println!("host after drain={}", ledger.used(Tier::Host));
    Ok(())
}

#[cfg(test)]
#[tokio::test]
async fn one_resident_serves_logits_and_cancellable_generation() -> Result<()> {
    use nxrt_engine::pipeline::program::{Budget, SelectionRequest};
    let root = tempfile::tempdir()?;
    language(root.path())?;
    let host = Runtime::builder().memory_limit(600 << 20).build().await?;
    let selected = host
        .inspect_package(root.path(), &TensorRegistry::default())?
        .resolve(None, ("nxrt.tensor", 1))?;
    ensure!(
        selected.descriptor().generation.contains_key("reply"),
        "missing declared generation view"
    );
    let model = selected.finite().await?;
    let request = |selection| TokenStream {
        rendering: TokenRendering::Generated,
        interface: "reply".into(),
        prompt: TokenPrompt::Text {
            prompt: "a".into(),
            max_tokens: std::num::NonZeroUsize::MIN,
        },
        limit: 4,
        selection,
        step: Some(Budget {
            instructions: 100,
            events: 0,
            bytes: 4096,
        }),
        output: Limits {
            items: std::num::NonZeroUsize::MIN,
            bytes: 128.try_into().unwrap(),
        },
    };
    let inputs = || -> Result<_> {
        Ok(vec![(
            "ids".to_owned(),
            TensorPacket::copy(&Tensor::from_i64(&[1, 1], &[0])?)?,
        )])
    };
    let policy = SelectionRequest::from_sampling_json(
        br#"{"select":"categorical","seed":42,"stages":[{"top_k":3},{"temperature":4.0}]}"#,
    )?;
    let mut empty = request(policy.clone());
    empty.limit = 0;
    let mut run = model.start_tokens(empty).await?;
    assert!(matches!(next(&mut run), Delivery::Terminal(outcome)
        if matches!(*outcome, StreamOutcome::Completed)));
    assert_eq!(run.control.metrics().output.accepted, 0);
    for (selection, expected) in [
        (Default::default(), [1, 1, 1, 1]),
        (policy.clone(), [0, 1, 0, 1]),
        (policy, [0, 1, 0, 1]),
    ] {
        let mut run = model.start_tokens(request(selection)).await?;
        let mut words = Vec::new();
        for token in expected {
            let Delivery::Publication(event) = next(&mut run) else {
                bail!("missing token")
            };
            assert_eq!(event.token, token);
            words.push(if token == 0 { "a" } else { "k" });
            assert_eq!(event.text.as_deref(), Some(words.join(" ").as_str()));
        }
        assert!(
            matches!(next(&mut run),Delivery::Terminal(outcome) if matches!(*outcome,StreamOutcome::Completed))
        );
        let values = model.run(inputs()?, vec!["logits".into()]).await?;
        assert_eq!(values[0].tensor().to_vec_f32(), [0., 1., 0.]);
    }
    let mut stalled = model.start_tokens(request(Default::default())).await?;
    let Delivery::Publication(held) = next(&mut stalled) else {
        bail!("missing first token")
    };
    let busy = model
        .run(inputs()?, vec!["logits".into()])
        .await
        .err()
        .ok_or_else(|| anyhow::anyhow!("busy worker accepted a call"))?;
    assert!(busy.to_string().contains("busy"), "{busy:#}");
    model.unload().await?;
    assert!(
        matches!(next(&mut stalled),Delivery::Terminal(outcome) if matches!(*outcome,StreamOutcome::Cancelled))
    );
    assert_eq!(held.token, 1);
    host.shutdown().await
}

#[cfg(test)]
#[tokio::test]
async fn named_audio_uses_both_prompt_rows_and_retries_after_budget_failure() -> Result<()> {
    use nxrt_engine::application::text::AudioRender;

    let dir = tempfile::tempdir()?;
    let root = dir.path();
    language_assets(root)?;
    fs::write(
        root.join("prompt.json"),
        serde_json::to_vec(&json!({
            "segments":[{"field":"instructions"},{"literal":" "},{"field":"input","required":true}],
            "max_input_tokens":4,"max_output_units":4,
            "guidance_rows":{"replace_from":1,"preserve_trailing":0,"unconditional_token_id":2}
        }))?,
    )?;
    fs::write(
        root.join("voice.onnx.textproto"),
        r#"ir_version: 11
opset_import { version: 29 }
graph {
 name:"rows"
 input {name:"X" type {tensor_type {elem_type:7 shape {dim {dim_value:2} dim {dim_param:"seq"}}}}}
 initializer {name:"axes" data_type:7 dims:1 int64_data:0}
 node {input:"X" output:"F" op_type:"Cast" attribute {name:"to" type:INT i:1}}
 node {input:"F" input:"axes" output:"Y" op_type:"Unsqueeze"}
 output {name:"Y" type {tensor_type {elem_type:1 shape {dim {dim_value:1} dim {dim_value:2} dim {dim_param:"seq"}}}}}
}"#,
    )?;
    let say = json!({"program":"render","contract":"pkg.nxrt.text.assembly@1",
        "parameters":{"tokens":"ids","tokenizer":"text.json","processor":"prompt.json",
        "add_special_tokens":false,"max_utf8_bytes":128}});
    save(
        root,
        &json!({
            "schema_version":"v3","default":"render","components":{"sound":{"graph":"voice.onnx.textproto"}},
            "programs":{"render":{"inputs":{"ids":{"dtype":"int64","shape":[2,"seq"]}},
                "outputs":{"samples":{"dtype":"float32","shape":[1,2,"seq"]}},
                "body":[{"invoke":{"component":"sound","inputs":{"X":"ids"},"outputs":{"Y":"wave"}}},
                        {"emit":{"output":"samples","value":"wave"}}]}},
            "interfaces":{"say":say,"other":say,"listen":{"program":"render","contract":"pkg.nxrt.audio@1",
              "parameters":{"output":"samples","delivery":"buffered","channels":2,"sample_rate_hz":24000,
              "container":"raw","encoding":"pcm_f32_le"}}}
        }),
    )?;
    let host = Runtime::builder().memory_limit(600 << 20).build().await?;
    let inspect = || host.inspect_package(root, &TensorRegistry::default());
    let contract = (nxrt_engine::application::text::ID, 1);
    assert!(inspect()?.resolve(None, contract).is_err());
    let model = inspect()?.resolve(Some("say"), contract)?.finite().await?;
    let render = |limit| {
        model.render_audio(AudioRender::new(
            "a".into(),
            "k".into(),
            "listen".into(),
            limit,
        ))
    };
    assert!(render(15).await.is_err());
    let audio = render(16).await?;
    assert_eq!(
        audio.bytes,
        [1f32, 1., 0., 2.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    model.unload().await?;
    host.shutdown().await
}
