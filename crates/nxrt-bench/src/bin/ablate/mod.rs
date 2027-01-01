mod discovery;
mod feedback;
mod inputs;
use discovery::Catalog;
mod provider;
mod reload;
use anyhow::{Context, Result, bail, ensure};
use nxrt_optimizer::ablation::{Ablation, Fusion};
use nxrt_session::{InferenceSession, Tensor};
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc, time::Instant};

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = "cpu")]
    ep: String,
    /// Enumerate enrolled rules, including required and opaque boundaries.
    #[arg(long)]
    list: bool,
    /// Discover a trusted V1 plugin. --ep amdgpu selects Native strict Device execution.
    #[arg(long)]
    plugin: bool,
    /// Select masked region or aggregate recording for the strict AMDGPU plugin.
    #[arg(long,requires="plugin",value_parser=["masked","aggregate"])]
    amdgpu_profile: Option<String>,
    /// Verify selection and output parity without timing.
    #[arg(long)]
    verify_only: bool,
    /// Compare both arms with named ONNX TensorProto files (inline raw_data, model output order).
    #[arg(long)]
    reference_output: Vec<PathBuf>,
    /// Override only the independent reference absolute tolerance.
    #[arg(long, requires = "reference_output")]
    reference_atol: Option<f64>,
    /// Also accept one adjacent finite FP16/BF16 value against the independent reference only.
    #[arg(long, requires = "reference_output")]
    reference_adjacent: bool,
    /// Include exact qualification output fingerprints for paired timing comparisons.
    #[arg(long, conflicts_with = "verify_only")]
    output_digest: bool,
    /// Reload the enabled ONNX graph with optional rewrites disabled.
    /// A declined or unverified control still fails an explicit request.
    #[arg(long)]
    verify_reload: bool,
    /// Fixed-shape output feedback and exact per-step references (JSON).
    #[arg(long)]
    feedback: Option<PathBuf>,
    /// Disable named rules independently of family alternatives. Implied by the all sweep.
    #[arg(long)]
    exact: bool,
    #[arg(long)]
    model: Option<PathBuf>,
    /// all sweeps individual rules. all-off disables them together. A comma list or group is one arm.
    #[arg(long, default_value = "all")]
    fusion: String,
    /// Trusted native library (Drift/MLX) or SDK directory (AMDGPU/QNN).
    #[arg(long)]
    library: Option<PathBuf>,
    #[arg(long, default_value = "metal")]
    backend: String,
    #[arg(long, default_value_t = 0)]
    device: u32,
    /// Override a dynamic input, e.g. --shape input_ids=1,128.
    #[arg(long)]
    shape: Vec<String>,
    /// Supply exact little-endian input bytes, e.g. --input ids=ids.bin.
    #[arg(long)]
    input: Vec<String>,
    #[arg(long, default_value_t = 5)]
    runs: u32,
    #[arg(long, default_value_t = 1)]
    warmup: u32,
    #[arg(long, default_value_t = 1e-4)]
    atol: f64,
    #[arg(long, default_value_t = 1e-4)]
    rtol: f64,
}
fn report(policy: &Ablation) -> Value {
    Value::Object(policy.snapshot().into_iter().map(|(r,c)|(format!("{}/{}",r.key().0,r.key().1),
        json!({"attempts":c.attempts,"proposals":c.proposals,"changed":c.changed,"skipped":c.skipped}))).collect())
}
// Empty plugin reports are not executable work. Normalize them before
// comparing either the rendered plan or the compiler evidence.
fn partitions(policy: &Ablation) -> Vec<Vec<String>> {
    policy
        .partitions()
        .into_iter()
        .filter_map(|mut ops| {
            ops.retain(|op| !op.trim().is_empty());
            (!ops.is_empty()).then_some(ops)
        })
        .collect()
}
// Frame each output by ONNX type, rank and dimensions. Retain output order
// so a permutation or a view change cannot pass a cross-build comparison.
fn output_digests(outputs: &[Tensor]) -> Result<Vec<String>> {
    use sha2::{Digest, Sha256};
    outputs
        .iter()
        .map(|output| {
            let mut hash = Sha256::new();
            hash.update(output.dtype.to_onnx().to_le_bytes());
            hash.update((output.shape.len() as u64).to_le_bytes());
            for &dim in &output.shape {
                hash.update((dim as u64).to_le_bytes());
            }
            hash.update(output.try_as_host_bytes()?);
            Ok(hex::encode(hash.finalize()))
        })
        .collect()
}

#[test]
fn output_fingerprints_distinguish_common_mode_changes() -> Result<()> {
    use nxrt_ir::DataType::{Float32, Int32};
    let pair = |ty, shape, byte| -> Result<_> {
        output_digests(&[
            Tensor::from_raw(Float32, vec![1], &[0; 4])?,
            Tensor::from_raw(ty, shape, &[byte; 4])?,
        ])
    };
    let reference = pair(Float32, vec![1], 0)?;
    assert_eq!(reference.len(), 2);
    assert_eq!(reference[0], reference[1]);
    for changed in [
        pair(Int32, vec![1], 0)?,
        pair(Float32, vec![1, 1], 0)?,
        pair(Float32, vec![1], 1)?,
    ] {
        assert_eq!(reference[0], changed[0]);
        assert_ne!(reference[1], changed[1]);
    }
    Ok(())
}

fn plan(s: &InferenceSession, policy: &Ablation) -> Result<Vec<String>> {
    let g = s.graph();
    Ok(g.topological_order()
        .map_err(|e| anyhow::anyhow!("invalid final plan {e:?}"))?
        .into_iter()
        .map(|id| {
            let n = g.node(id);
            format!("{}::{}", n.domain(), n.op_type)
        })
        .chain(
            partitions(policy)
                .into_iter()
                .map(|ops| format!("partition {ops:?}")),
        )
        .collect())
}
// A diagnostic counter alone cannot distinguish a committed rewrite from
// a candidate replaced by a fallback. Compiler decisions additionally need
// observable changes to the provider's executable plan.
fn verified_changes(
    on: &Ablation,
    off: &Ablation,
    original: &[String],
    other: &[String],
) -> Vec<String> {
    if original == other {
        return Vec::new();
    }
    let observed = off.snapshot();
    // A grouped control is invalid if any disabled implementation still
    // ran, even when another member correctly reported a skip.
    if observed
        .iter()
        .any(|(rule, c)| !off.allows(rule) && c.changed > 0)
    {
        return Vec::new();
    }
    let active = partitions(on);
    let control = partitions(off);
    let compiled = !active.is_empty() && !control.is_empty() && active != control;
    on.snapshot()
        .into_iter()
        .filter(|(rule, c)| {
            !off.allows(rule)
                // Another rule may have changed the plan while this
                // candidate was rejected by the partition boundary.
                && c.changed > 0
                && (rule.descriptor().2 != "compiler" || compiled)
                && observed.get(rule).is_some_and(|x| x.skipped > 0)
        })
        .map(|(rule, _)| format!("{}/{}", rule.key().0, rule.key().1))
        .collect()
}

#[test]
fn compiler_counter_without_different_committed_work_is_unverified() {
    let rule = Fusion::new("test", "projection", "compiler", None);
    let on = Ablation::default().observed();
    let off = Ablation::default().without_exact([rule.clone()]).observed();
    assert!(on.select(rule.clone()));
    assert!(!off.select(rule));
    let plan = ["MatMul".to_string()];
    let other = ["Transpose".to_string()];
    assert!(verified_changes(&on, &off, &plan, &plan).is_empty());
    assert!(verified_changes(&on, &off, &plan, &other).is_empty());
    on.compiled_partition(plan.clone().into_iter());
    off.compiled_partition(std::iter::empty());
    off.compiled_partition(["  ".to_string()].into_iter());
    assert!(verified_changes(&on, &off, &plan, &other).is_empty());
    off.compiled_partition(plan.clone().into_iter());
    assert!(verified_changes(&on, &off, &plan, &other).is_empty());
    off.compiled_partition(other.clone().into_iter());
    assert_eq!(
        verified_changes(&on, &off, &plan, &other),
        ["test/projection"]
    );
    let hidden = Fusion::new("test", "hidden", "private", None);
    let both = off.without_exact([hidden.clone()]);
    both.changed(hidden);
    assert!(verified_changes(&on, &both, &plan, &other).is_empty());
}

#[test]
fn grouped_plan_change_never_credits_a_declined_proposal() {
    let a = Fusion::new("test", "accepted", "private", None);
    let b = Fusion::new("test", "rejected", "private", None);
    let on = Ablation::default().observed();
    let off = Ablation::default()
        .without_exact([a.clone(), b.clone()])
        .observed();
    assert!(on.select(a.clone()));
    assert!(on.propose(b.clone()));
    assert!(!off.select(a));
    assert!(!off.select(b));
    assert_eq!(
        verified_changes(&on, &off, &["fused".into()], &["source".into()]),
        ["test/accepted"]
    );
}

// Timing first use in a separate session would change the provider's
// instance identity and omit lazy compilation from the qualifying run.
// Capture once, publish only for arms that pass plan and output checks.
#[derive(Default)]
struct Startup {
    provider_ms: f64,
    session_ms: f64,
    first_run_ms: f64,
}
impl Startup {
    fn report(&self) -> Value {
        json!({"provider_ms":self.provider_ms,"session_ms":self.session_ms,"first_run_ms":self.first_run_ms})
    }
}
fn measure<T>(enabled: bool, ms: &mut f64, run: impl FnOnce() -> Result<T>) -> Result<T> {
    let start = enabled.then(Instant::now);
    let value = run()?;
    if let Some(start) = start {
        *ms = start.elapsed().as_secs_f64() * 1000.;
    }
    Ok(value)
}
// Snapshot only outside the measured loop. A sweep reuses the enabled
// session, so report per-pair deltas, never its lifetime totals as work.
fn cache_window(start: nxrt_session::CacheStats, end: nxrt_session::CacheStats) -> Result<Value> {
    let delta = |after: u64, before| {
        after
            .checked_sub(before)
            .context("kernel cache counters reset during sampling, retry with a stable session")
    };
    Ok(json!({
        "entries_before": start.entries,
        "entries_after": end.entries,
        "hits": delta(end.hits, start.hits)?,
        "misses": delta(end.misses, start.misses)?,
        "rebinds": delta(end.rebinds, start.rebinds)?,
        "prebind_hits": delta(end.prebind_hits, start.prebind_hits)?,
        "workspace_probes": delta(end.workspace_probes, start.workspace_probes)?,
        "workspace_prebind_hits": delta(end.workspace_prebind_hits, start.workspace_prebind_hits)?,
        "evictions": delta(end.evictions, start.evictions)?,
    }))
}

#[test]
fn cache_window_excludes_warmup_and_rejects_counter_resets() {
    let start = nxrt_session::CacheStats {
        entries: 2,
        prebind_hits: 99,
        workspace_probes: 3,
        misses: 1,
        ..Default::default()
    };
    let end = nxrt_session::CacheStats {
        entries: 1,
        prebind_hits: 102,
        workspace_probes: 4,
        misses: 2,
        rebinds: 1,
        evictions: 2,
        ..Default::default()
    };
    let window = cache_window(start, end).unwrap();
    assert_eq!(window["entries_after"], 1);
    assert_eq!(window["prebind_hits"], 3);
    assert_eq!(window["workspace_probes"], 1);
    assert_eq!(window["misses"], 1);
    assert_eq!(window["rebinds"], 1);
    assert!(cache_window(end, start).is_err());
}

fn sample(s: &mut InferenceSession, inputs: &[(&str, &Tensor)]) -> Result<f64> {
    let t = Instant::now();
    std::hint::black_box(s.run(inputs)?);
    Ok(t.elapsed().as_secs_f64() * 1000.)
}
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) * 0.5
}
impl Args {
    pub fn run(self) -> Result<()> {
        ensure!(
            self.amdgpu_profile.is_none() || (self.plugin && self.ep == "amdgpu"),
            "--amdgpu-profile requires --plugin --ep amdgpu"
        );
        let catalog = Catalog::discover(&self)?;
        let rules = &catalog.rules;
        if self.list {
            for r in rules {
                let (owner, name, group) = r.descriptor();
                println!(
                    "{}",
                    json!({"owner":owner,"rule":name,"group":group,"optional":r.optional(),"family":r.family().1,"family_owner":r.family().0})
                );
            }
            return Ok(());
        }
        ensure!(
            self.runs > 0
                && self.reference_atol.is_none_or(|v| v.is_finite() && v >= 0.)
                && self.atol.is_finite()
                && self.rtol.is_finite()
                && self.atol >= 0.
                && self.rtol >= 0.,
            "use positive --runs and finite nonnegative tolerances"
        );
        ensure!(
            self.device == 0 || matches!(self.ep.as_str(), "cuda" | "amdgpu"),
            "nonzero --device requires cuda or amdgpu"
        );
        let sweep = self.fusion == "all";
        let mut groups = Vec::new();
        // Explicit controls depend only on the discovered catalog. Reject
        // invalid requests before touching a model or executing a baseline.
        if !sweep {
            let mut selected = Vec::new();
            for token in self.fusion.split(',') {
                let found: Vec<_> = rules
                    .iter()
                    .filter(|r| {
                        r.optional()
                            && (!self.exact || r.descriptor().2 != "family")
                            && (token == "all-off"
                                || r.descriptor().1 == token
                                || r.descriptor().2 == token
                                || format!("{}/{}", r.key().0, r.key().1) == token)
                    })
                    .cloned()
                    .collect();
                ensure!(
                    !found.is_empty(),
                    "unknown or non-ablatable rule/group {token}, check --list"
                );
                ensure!(
                    found.len() == 1 || !found.iter().any(|r| r.key().1 == token),
                    "ambiguous rule {token}, qualify with owner/name"
                );
                selected.extend(found);
            }
            selected.sort_unstable();
            selected.dedup();
            groups.push(selected);
        }
        let path = self
            .model
            .as_ref()
            .context("provide --model model.onnx or --list")?;
        let (g, w) = nxrt_loader::load_model_with_weights(path, &Default::default())?;
        nxrt_session::diagnostics::enable_activation_memory_plan_for_process();
        let timed = !self.verify_only;
        let build = |policy: Ablation| -> Result<(InferenceSession, u64, Startup)> {
            let mut startup = Startup::default();
            let id = discovery::instance_id();
            let ep = measure(timed, &mut startup.provider_ms, || {
                self.provider(policy, &catalog, id)
            })?;
            let graph = g.clone();
            let weights = w.clone();
            let s = measure(timed, &mut startup.session_ms, || {
                Ok(InferenceSession::from_graph_with_provider(
                    graph,
                    weights,
                    path.parent().unwrap(),
                    ep,
                    None,
                )?)
            })?;
            ensure!(
                s.execution_provider_fallback_report().is_none(),
                "unexpected fallback"
            );
            Ok((s, id, startup))
        };
        let on = Ablation::default().observed();
        let (mut reference, reference_id, mut default_startup) = build(on.clone())?;
        let tensors = self.inputs(&reference)?;
        let inputs: Vec<_> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let expected = measure(timed, &mut default_startup.first_run_ms, || {
            Ok(reference.run(&inputs)?)
        })?;
        let trajectory = self
            .feedback
            .as_deref()
            .map(|path| feedback::Trajectory::load(path, &reference, &inputs, &expected))
            .transpose()?;
        if let Some(t) = &trajectory {
            t.follow(&mut reference, &inputs, Some(&expected))
                .context("enabled feedback")?;
        }
        // A dynamic provider may defer final selection until its first Compute.
        catalog.import(&on, reference_id)?;
        let original = plan(&reference, &on)?;
        let golden = self.references(&reference, &expected)?;
        let active_error = self.compare_reference(golden.as_deref(), &expected, "enabled path")?;
        let stats = on.snapshot();
        let mut active = json!({
            "ep":self.ep,"model":path,"profile":if cfg!(debug_assertions){"debug"}else{"release"},
            "plan":original,"stats":report(&on),
            "activation_peak_bytes":reference.activation_memory_plan_stats().map(|p|p.peak_bytes)
        });
        // A declined control has no output to compare. Keep the independently
        // qualified active result visible without crediting a timing pair.
        if let Some(error) = active_error {
            active["reference_max_abs"] = json!(error);
        }
        println!("{active}");
        drop(active);
        if sweep {
            for r in rules
                .iter()
                .filter(|r| r.optional() && r.descriptor().2 != "family")
            {
                if stats
                    .get(r)
                    .is_some_and(|c| c.changed > 0 || c.proposals > 0)
                {
                    groups.push(vec![r.clone()]);
                } else {
                    println!(
                        "{}",
                        json!({"rule":r.descriptor().1,"status":"no_observed_hit"})
                    );
                }
            }
        }
        let mut failures = 0;
        for group in groups {
            let names: Vec<_> = group
                .iter()
                .map(|x| format!("{}/{}", x.key().0, x.key().1))
                .collect();
            let off = if sweep || self.exact {
                Ablation::default().without_exact(group.iter().cloned())
            } else {
                Ablation::default().without(group.iter().cloned())
            }
            .observed();
            let (mut control, control_id, mut disabled_startup) = match build(off.clone()) {
                Ok(s) => s,
                Err(e) => {
                    println!(
                        "{}",
                        json!({"rules":names,"status":"unsupported","reason":format!("{e:#}")})
                    );
                    failures += usize::from(!sweep);
                    continue;
                }
            };
            let actual = measure(timed, &mut disabled_startup.first_run_ms, || {
                Ok(control.run(&inputs)?)
            })?;
            if let Some(t) = &trajectory {
                t.follow(&mut control, &inputs, Some(&actual))
                    .context("disabled feedback")?;
            }
            catalog.import(&off, control_id)?;
            let other = plan(&control, &off)?;
            let observed_rules = verified_changes(&on, &off, &original, &other);
            // Even an unchanged plan can produce wrong values. Check every
            // completed control before deciding whether it qualifies for timing.
            let control_error =
                self.compare_reference(golden.as_deref(), &actual, "disabled path")?;
            let (max_error, ok) = self.compare(&expected, &actual)?;
            if !ok {
                failures += 1;
                println!(
                    "{}",
                    json!({"rules":names,"status":"mismatch","max_abs":max_error})
                );
                continue;
            }
            let mut result = json!({"rules":names,"status":"verified","observed_rules":observed_rules,"max_abs":max_error,"stats":report(&off),"plan":other});
            if let (Some(enabled), Some(disabled)) = (active_error, control_error) {
                result["reference_max_abs"] = json!({"default": enabled, "disabled": disabled});
                result["reference_tolerance"] = json!({"atol":self.reference_atol.unwrap_or(self.atol), "rtol":self.rtol, "adjacent_narrow":self.reference_adjacent});
            }
            if let Some(t) = &trajectory {
                result["feedback_steps"] = json!(t.len());
                result["timing_scope"] = json!("sum_session_run_ms_per_sequence");
            }
            if observed_rules.is_empty() {
                result["status"] = json!("unverified");
                println!("{result}");
                failures += usize::from(!sweep);
                continue;
            }
            if self.verify_only {
                println!("{result}");
                continue;
            }
            let sample = |s: &mut InferenceSession, inputs: &[(&str, &Tensor)]| match &trajectory {
                Some(t) => t.follow(s, inputs, None),
                None => sample(s, inputs),
            };
            for _ in 0..self.warmup {
                sample(&mut reference, &inputs)?;
                sample(&mut control, &inputs)?;
            }
            let on_cache = reference.cache_stats();
            let off_cache = control.cache_stats();
            let mut a = Vec::new();
            let mut b = Vec::new();
            for i in 0..self.runs {
                if i % 2 == 0 {
                    a.push(sample(&mut reference, &inputs)?);
                    b.push(sample(&mut control, &inputs)?);
                } else {
                    b.push(sample(&mut control, &inputs)?);
                    a.push(sample(&mut reference, &inputs)?);
                }
            }
            let (x, y) = (median(&mut a), median(&mut b));
            result["kernel_cache"] = json!({
                "default": cache_window(on_cache, reference.cache_stats())?,
                "disabled": cache_window(off_cache, control.cache_stats())?,
            });
            result["status"] = json!("ok");
            result["activation_peak_bytes"] =
                json!(control.activation_memory_plan_stats().map(|p| p.peak_bytes));
            result["default_startup"] = default_startup.report();
            result["disabled_startup"] = disabled_startup.report();
            result["default_ms"] = json!(x);
            result["disabled_ms"] = json!(y);
            result["speedup"] = json!(y / x);
            result["warmup"] = json!(self.warmup);
            result["runs"] = json!(self.runs);
            // Hash the two qualifying runs only after the timed samples.
            if self.output_digest {
                result["default_output_sha256"] = json!(output_digests(&expected)?);
                result["disabled_output_sha256"] = json!(output_digests(&actual)?);
            }
            println!("{result}");
        }
        // Reload qualifies only the enabled session. A provider may safely
        // refuse the disabled path (for example, expanding a packed bank).
        // Preserve the original control failure after independent replay.
        if self.verify_reload {
            drop((g, w, on));
            self.verify_reload(
                &catalog,
                reference,
                &inputs,
                expected,
                &original,
                trajectory.as_ref(),
            )?;
        }
        ensure!(
            failures == 0,
            "{failures} ablation arms failed validation, inspect the JSON status and check --list"
        );
        Ok(())
    }
}
