//! Controlled CPU comparison of dynamic, specialized and split decoder plans.
//! Run "pack CHECKPOINT NEW_DIRECTORY" once, then "MODE DIRECTORY JSON_TOKEN_IDS".
use anyhow::{Context, Result, ensure};
use nxrt_loader::{PackageGraphs, PackageRoot, archive::Members};
use nxrt_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use nxrt_session::{
    ExecutionProviderOrder, SessionResources, SharedWeightGroup, Tensor, apply_dimension_overrides,
    cpu_allocator,
    state::{InvocationSession, KvOwner},
};
use onnx_transformers_importer::{
    DenseHistoryOptions, ImportOptions, LogitsRows, import_dense_with_history_checkpoint,
};
use serde_json::{Value, json};
use std::{fs, path::Path, sync::Arc, time::Instant};

#[derive(Debug)]
struct Admission;
impl ExternalMappingAdmission for Admission {
    fn reserve(
        &self,
        _: &Path,
        bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        if bytes > 1 << 30 {
            return Err("example supports up to 1 GiB per mapping".into());
        }
        Ok(Box::new(()))
    }
}

fn decoder_workflow(layers: usize) -> Value {
    let input = |name: &str, shape: Value| {
        json!({
            "contract":{"dtype":"int64", "shape":shape},
            "role":{"kind":"opaque"},
            "source":{"kind":"application", "name":name}
        })
    };
    let slots = (0..layers).map(|i| (format!("kv{i}"),json!({
        "value_type":{"domain":"pkg.nxrt.state", "name":"KVCache"},
        "initializer":"required",
        "bindings":{"decoder":{"input":format!("past.{i}"), "successor":format!("present.{i}")}}
    }))).collect::<serde_json::Map<_,_>>();
    json!({"schema_version":"v2", "pipeline":{"workflow":{
        "inputs":{
            "ids":input("ids",json!(["batch", "tokens"])),
            "positions":input("positions",json!(["batch", "tokens"])),
            "rows":input("rows",json!(["batch", "logits_rows"]))
        },
        "outputs":{"scores":{"contract":{"dtype":"float32", "shape":["batch", "logits_rows", "vocab"]}, "role":"tensor", "stage":"pre_adapter"}},
        "components":{"decoder":{"implementation":{"kind":"onnx", "artifact":"decoder.onnx"}}},
        "slot_groups":{"history":{"binding":{"slots":slots}}},
        "steps":[
            {"kind":"invoke", "component":"decoder", "inputs":{"input_ids":"ids", "position_ids":"positions", "rows":"rows"}, "outputs":{"logits":"selected"}},
            {"kind":"emit", "value":"selected", "output":"scores", "mode":"replace"}
        ]
    }}})
}

fn pack(src: &Path, dir: &Path) -> Result<()> {
    use nxrt_model_io::{WeightExport, pack_directory, write_external_graph};
    fs::create_dir(dir).with_context(|| {
        format!(
            "choose an unused output directory, failed to create {}",
            dir.display()
        )
    })?;
    let temp = tempfile::tempdir_in(dir)?;
    let root = temp.path();
    for file in ["model.safetensors", "config.json"] {
        fs::copy(src.join(file), root.join(file))
            .with_context(|| format!("expected {file} under {}", src.display()))?;
    }
    let imported = import_dense_with_history_checkpoint(
        root,
        Arc::new(Admission),
        ImportOptions::default(),
        None,
        DenseHistoryOptions {
            logits_rows: LogitsRows::PerLane("rows"),
            ..Default::default()
        },
    )?;
    let cfg: Value = serde_json::from_slice(&fs::read(root.join("config.json"))?)?;
    fs::remove_file(root.join("config.json"))?;
    let mut doc = decoder_workflow(
        cfg["num_hidden_layers"]
            .as_u64()
            .context("expected num_hidden_layers in config.json")? as usize,
    );
    let graph = root.join("decoder.onnx");
    write_external_graph(
        &graph,
        &nxrt_loader::Model::new(&imported.graph).with_weights(&imported.weights),
        WeightExport::External,
    )?;
    let metadata = root.join("inference_metadata.json");
    nxrt_metadata::parser::parse_metadata_json(&doc)?;
    fs::write(&metadata, doc.to_string())?;
    pack_directory(root, &dir.join("single.nxrtpackage"))?;
    // Control: identical graph bytes at two distinct paths isolate serialization.
    fs::copy(&graph, root.join("next.onnx"))?;
    add_split_entry(&mut doc);
    nxrt_metadata::parser::parse_metadata_json(&doc)?;
    fs::write(metadata, doc.to_string())?;
    pack_directory(root, &dir.join("split.nxrtpackage"))
}

fn add_split_entry(doc: &mut Value) {
    let mut next = doc["pipeline"]["workflow"].clone();
    next.as_object_mut().unwrap().remove("components");
    next["steps"][0]["component"] = json!("next");
    for slot in next["slot_groups"]["history"]["binding"]["slots"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        slot["bindings"] = json!({"next":slot["bindings"]["decoder"]});
    }
    doc["pipeline"]["workflow"]["components"]["next"] =
        json!({"implementation":{"kind":"onnx", "artifact":"next.onnx"}});
    doc["pipeline"]["additional_workflows"] = json!({"next":next});
}

const GENERATED: usize = 16;
fn measure(mode: &str, dir: &Path, prompt: &[i64], repeat: usize) -> Result<()> {
    let width = prompt.len();
    let split = mode == "split";
    let fixed = mode != "dynamic";
    let path = dir.join(if split {
        "split.nxrtpackage"
    } else {
        "single.nxrtpackage"
    });
    let start = Instant::now();
    let mut loader = PackageGraphs::new(
        PackageRoot::Members {
            label: path.as_path().into(),
            source: Arc::new(Members::open(&path)?),
        },
        Some(Arc::new(Admission)),
    );
    let (graph, weights) =
        loader.executable(&path.join("decoder.onnx"), &[], &Default::default())?;
    let next = if split {
        Some(loader.executable(&path.join("next.onnx"), &[], &Default::default())?)
    } else {
        None
    };
    let load = start.elapsed();
    let prepare = Instant::now();
    let layers = graph
        .inputs()
        .iter()
        .filter(|&&id| {
            graph
                .value(id)
                .name
                .as_deref()
                .is_some_and(|s| s.starts_with("past."))
        })
        .count();
    ensure!(layers > 0, "expected past.N decoder inputs, rerun pack");
    let names = (0..layers).map(|i| format!("past.{i}")).collect::<Vec<_>>();
    let outputs = (0..layers)
        .map(|i| format!("present.{i}"))
        .collect::<Vec<_>>();
    let owner = KvOwner::dense((width + GENERATED).try_into()?);
    let owners = names
        .iter()
        .map(|n| (n.as_str(), owner.clone()))
        .collect::<Vec<_>>();
    let group = SharedWeightGroup::new("comparison");
    let resources = SessionResources::from(ExecutionProviderOrder::new(cpu_allocator()))
        .weight_sharing_group(&group);
    let mut sources = vec![(graph, weights)];
    if fixed {
        sources.push(next.unwrap_or_else(|| sources[0].clone()));
    }
    let mut plans = Vec::new();
    for (index, (mut g, w)) in sources.into_iter().enumerate() {
        if fixed {
            apply_dimension_overrides(
                &mut g,
                &[
                    ("input_ids".into(), 0, 1),
                    ("input_ids".into(), 1, if index == 0 { width } else { 1 }),
                    ("rows".into(), 1, 1),
                ],
            )?;
        }
        plans.push(InvocationSession::new(g, w, resources.clone(), &owners)?);
    }
    let build = prepare.elapsed();
    for run in 0..2 {
        let mut tokens = prompt.to_vec();
        let mut generated = Vec::new();
        let begin = Instant::now();
        let mut past = Vec::new();
        for name in &names {
            let mut req = plans[0].shared_state_input(name)?.kv_requirements()?;
            req.batch = Some(1);
            past.push(plans[0].empty_with(name, req.empty_history()?)?);
        }
        let mut first = std::time::Duration::ZERO;
        let mut handoff = first;
        let mut pos = 0;
        for i in 0..GENERATED {
            let n = tokens.len();
            let ids = Tensor::from_i64(&[1, n], &tokens)?;
            let positions = Tensor::from_i64(&[1, n], &(pos..pos + n as i64).collect::<Vec<_>>())?;
            let rows = Tensor::from_i64(&[1, 1], &[n as i64 - 1])?;
            let bindings = names
                .iter()
                .zip(&past)
                .map(|(n, v)| (n.as_str(), v))
                .collect::<Vec<_>>();
            let result = plans[usize::from(fixed && i > 0)].invoke(
                &[
                    ("input_ids", &ids),
                    ("position_ids", &positions),
                    ("rows", &rows),
                ],
                &bindings,
            )?;
            let snapshot = Instant::now();
            for (slot, name) in past.iter_mut().zip(&outputs) {
                *slot = result.state(name)?.clone();
            }
            if i == 0 {
                handoff = snapshot.elapsed();
            }
            let logits = result.tensor("logits")?.to_vec_f32();
            ensure!(
                !logits.is_empty() && logits.iter().all(|x| x.is_finite()),
                "invalid logits at step {i} for {mode}, check checkpoint and input IDs"
            );
            let id = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as i64;
            generated.push(id);
            tokens = vec![id];
            pos += n as i64;
            if i == 0 {
                first = begin.elapsed();
            }
        }
        let total = begin.elapsed();
        for slot in &past {
            ensure!(
                slot.history()?.length == width + GENERATED - 1,
                "incorrect {mode} final KV length for {width} inputs"
            );
        }
        println!(
            "{}",
            json!({
                "mode": mode, "width": width,
                "repeat": repeat, "run": run, "tokens": generated,
                "load_ms": load.as_secs_f64() * 1e3,
                "prepare_ms": build.as_secs_f64() * 1e3,
                "ttft_ms": first.as_secs_f64() * 1e3,
                "tpot_ms": (total - first).as_secs_f64() * 1e3 / (GENERATED - 1) as f64,
                "tokens_s": GENERATED as f64 / total.as_secs_f64(),
                "snapshot_us": handoff.as_secs_f64() * 1e6,
                "variants": plans.len(), "package_bytes": path.metadata()?.len()
            })
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(
        args.len() == 4,
        "pack CHECKPOINT NEW_DIRECTORY or dynamic|specialized|split DIRECTORY JSON_TOKEN_IDS"
    );
    let dir = Path::new(&args[2]);
    if args[1] == "pack" {
        return pack(dir, Path::new(&args[3]));
    }
    ensure!(
        matches!(args[1].as_str(), "dynamic" | "specialized" | "split"),
        "choose dynamic, specialized or split"
    );
    let prompt = parse_prompt(&args[3])?;
    for repeat in 0..2 {
        measure(&args[1], dir, &prompt, repeat)?;
    }
    Ok(())
}

fn parse_prompt(input: &str) -> Result<Vec<i64>> {
    let prompt: Vec<i64> =
        serde_json::from_str(input).context("supply a JSON array of token IDs")?;
    ensure!(
        (2..=512).contains(&prompt.len()) && prompt.iter().all(|&id| id >= 0),
        "supply 2 to 512 nonnegative token IDs"
    );
    Ok(prompt)
}

#[test]
fn split_keeps_the_original_entry_and_all_state_ports() -> Result<()> {
    let mut doc = decoder_workflow(3);
    nxrt_metadata::parser::parse_metadata_json(&doc)?;
    let original = doc["pipeline"]["workflow"]["slot_groups"].clone();
    add_split_entry(&mut doc);
    nxrt_metadata::parser::parse_metadata_json(&doc)?;
    assert_eq!(original, doc["pipeline"]["workflow"]["slot_groups"]);
    let next = &doc["pipeline"]["additional_workflows"]["next"];
    assert_eq!(next["steps"][0]["component"], "next");
    for i in 0..3 {
        let port =
            &next["slot_groups"]["history"]["binding"]["slots"][format!("kv{i}")]["bindings"];
        assert_eq!(port["next"]["input"], format!("past.{i}"));
        assert_eq!(port["next"]["successor"], format!("present.{i}"));
        assert!(port.get("decoder").is_none());
    }
    Ok(())
}

#[test]
fn prompt_exercises_two_distinct_widths() {
    assert_eq!(parse_prompt("[0,42]").unwrap(), [0, 42]);
    for invalid in ["[1]", "[0,-1]", "42", &json!(vec![1; 513]).to_string()] {
        assert!(parse_prompt(invalid).is_err());
    }
}
