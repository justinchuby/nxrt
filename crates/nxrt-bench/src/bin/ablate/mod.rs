mod discovery;
mod inputs;
use discovery::Catalog;
mod provider;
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
    /// Discover a host plugin through its optional V1 extension. Use --ep for its provider name.
    #[arg(long)]
    plugin: bool,
    /// Verify selection and output parity without timing.
    #[arg(long)]
    verify_only: bool,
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
            policy
                .partitions()
                .into_iter()
                .map(|ops| format!("partition {ops:?}")),
        )
        .collect())
}
// A diagnostic counter alone cannot distinguish a committed rewrite from
// a candidate replaced by a fallback. Compiler decisions additionally need
// observable changes to the provider's executable plan.
fn verified_change(on: &Ablation, off: &Ablation, original: &[String], other: &[String]) -> bool {
    if original == other {
        return false;
    }
    let observed = off.snapshot();
    let partitions = on.partitions();
    let control = off.partitions();
    let compiled = !partitions.is_empty() && !control.is_empty() && partitions != control;
    on.snapshot().iter().any(|(rule, c)| {
        !off.allows(rule)
            && (if rule.descriptor().2 == "compiler" {
                compiled && c.changed > 0
            } else {
                c.changed > 0 || c.proposals > 0
            })
            && observed
                .get(rule)
                .is_some_and(|x| x.skipped > 0 && x.changed == 0)
    })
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
    assert!(!verified_change(&on, &off, &plan, &plan));
    assert!(!verified_change(&on, &off, &plan, &other));
    on.compiled_partition(plan.clone().into_iter());
    off.compiled_partition(plan.clone().into_iter());
    assert!(!verified_change(&on, &off, &plan, &other));
    off.compiled_partition(other.clone().into_iter());
    assert!(verified_change(&on, &off, &plan, &other));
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
        let path = self
            .model
            .as_ref()
            .context("provide --model model.onnx or --list")?;
        let (g, w) = nxrt_loader::load_model_with_weights(path, &Default::default())?;
        nxrt_session::diagnostics::enable_activation_memory_plan_for_process();
        let build = |policy: Ablation| -> Result<(InferenceSession, u64)> {
            let id = discovery::instance_id();
            let ep = self.provider(policy.clone(), &catalog, id)?;
            let s = InferenceSession::from_graph_with_provider(
                g.clone(),
                w.clone(),
                path.parent().unwrap(),
                ep,
                None,
            )?;
            ensure!(
                s.execution_provider_fallback_report().is_none(),
                "unexpected fallback"
            );
            Ok((s, id))
        };
        let on = Ablation::default().observed();
        let (mut reference, reference_id) = build(on.clone())?;
        let tensors = self.inputs(&reference)?;
        let inputs: Vec<_> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let expected = reference.run(&inputs)?;
        // A dynamic provider may defer final selection until its first Compute.
        catalog.import(&on, reference_id)?;
        let original = plan(&reference, &on)?;
        let stats = on.snapshot();
        println!(
            "{}",
            json!({"ep":self.ep,"model":path,"profile":if cfg!(debug_assertions){"debug"}else{"release"},"plan":original,"stats":report(&on),"activation_peak_bytes":reference.activation_memory_plan_stats().map(|p|p.peak_bytes)})
        );
        let sweep = self.fusion == "all";
        let mut groups = Vec::new();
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
        } else {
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
            let (mut control, control_id) = match build(off.clone()) {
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
            let actual = control.run(&inputs)?;
            catalog.import(&off, control_id)?;
            let other = plan(&control, &off)?;
            if !verified_change(&on, &off, &original, &other) {
                println!(
                    "{}",
                    json!({"rules":names,"status":"unverified","stats":report(&off),"plan":other})
                );
                failures += usize::from(!sweep);
                continue;
            }
            let (max_error, ok) = self.compare(&expected, &actual)?;
            if !ok {
                failures += 1;
                println!(
                    "{}",
                    json!({"rules":names,"status":"mismatch","max_abs":max_error})
                );
                continue;
            }
            if self.verify_only {
                println!(
                    "{}",
                    json!({"rules":names,"status":"verified","max_abs":max_error,"stats":report(&off),"plan":other})
                );
                continue;
            }
            for _ in 0..self.warmup {
                sample(&mut reference, &inputs)?;
                sample(&mut control, &inputs)?;
            }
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
            println!(
                "{}",
                json!({"rules":names,"status":"ok","plan":other,"stats":report(&off),"max_abs":max_error,"activation_peak_bytes":control.activation_memory_plan_stats().map(|p|p.peak_bytes),"default_ms":x,"disabled_ms":y,"speedup":y/x,"runs":self.runs})
            );
        }
        ensure!(
            failures == 0,
            "{failures} ablation arms failed validation, inspect the JSON status and check --list"
        );
        Ok(())
    }
}
