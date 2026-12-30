//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "mlx", [
        LinearAttention, Attention, RotaryEmbedding, LayerNormalization, RmsNormalization,
        Gelu, Activation, Gate, Projection,
        GroupedMatMulTranspose, ConstantFolding, DeadNodeElimination, MicrosoftDomainLowering, SimplifyViews,
    ];
    MlxPackedMatMul, "MlxPackedMatMul", "compiler";
    MlxPackedGather, "MlxPackedGather", "compiler";
    MlxPackedGrouped, "MlxPackedGrouped", "compiler";
    MlxQdq, "MlxQdq", "compiler";
    MlxLut4, "MlxLut4", "compiler";
    MlxPackedConv, "MlxPackedConv", "compiler";
    MlxRegional, "MlxRegional", "compiler";
    MlxCompiler, "MlxCompiler", "opaque";
}

use nxrt_optimizer::ablation::Ablation;
use std::{collections::BTreeMap, sync::Mutex};

// The map only routes diagnostic queries. Selection and counters belong to
// the EP, regardless of which thread compiles or queries its partitions.
static LIVE: Mutex<BTreeMap<u64, Ablation>> = Mutex::new(BTreeMap::new());
pub(crate) struct Registration(u64);
impl Registration {
    pub(crate) fn new(options: &str) -> Result<(Self, Ablation), &'static str> {
        let options: serde_json::Value =
            serde_json::from_str(options).map_err(|_| "expected a JSON fusion request")?;
        let id = options["id"]
            .as_u64()
            .filter(|id| *id != 0)
            .ok_or("provide a nonzero fusion instance ID")?;
        let disabled: Vec<(String, String)> =
            serde_json::from_value(options["disabled"].clone())
                .map_err(|_| "provide disabled rules as pairs of owner and name")?;
        let catalog = Rules::catalog();
        let mut policy = Ablation::default().observed();
        for (owner, name) in disabled {
            let rule = catalog
                .iter()
                .find(|r| r.key() == (&owner, &name) && r.optional())
                .ok_or("unknown or mandatory rule, check the diagnostics catalog")?;
            policy = policy.without_exact([rule.clone()]);
        }
        let mut live = LIVE
            .lock()
            .map_err(|_| "fusion diagnostics unavailable after panic")?;
        if live.contains_key(&id) {
            return Err("fusion instance ID in use, choose a fresh ID");
        }
        live.insert(id, policy.clone());
        Ok((Self(id), policy))
    }
}
impl Drop for Registration {
    fn drop(&mut self) {
        if let Ok(mut live) = LIVE.lock() {
            live.remove(&self.0);
        }
    }
}
fn payload(id: u64) -> Option<Vec<u8>> {
    if id == 0 {
        let rules = Rules::catalog();
        let rows: Vec<_> = rules
            .iter()
            .map(|r| {
                let (owner, name, group) = r.descriptor();
                let (fo, f) = r.family();
                (owner, name, group, fo, f)
            })
            .collect();
        serde_json::to_vec(&rows).ok()
    } else {
        let policy = LIVE.lock().ok()?.get(&id)?.clone();
        let report = policy.snapshot();
        let rows: Vec<_> = report
            .iter()
            .map(|(r, c)| {
                let (owner, name) = r.key();
                (owner, name, c.attempts, c.proposals, c.changed, c.skipped)
            })
            .collect();
        serde_json::to_vec(&(rows, policy.partitions())).ok()
    }
}
/// # Safety
/// A non-null output must be writable for capacity bytes.
pub(crate) unsafe extern "C" fn query(id: u64, out: *mut u8, capacity: usize) -> usize {
    std::panic::catch_unwind(|| {
        let bytes = payload(id)?;
        if !out.is_null() && capacity >= bytes.len() {
            // SAFETY: the caller supplies this writable buffer and the
            // freshly allocated response cannot overlap it.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
        }
        Some(bytes.len())
    })
    .ok()
    .flatten()
    .unwrap_or(usize::MAX)
}

#[test]
fn diagnostic_lifetime_is_bound_to_the_ep() {
    let opts = r#"{"id":72,"disabled":[["mlx","MlxPackedGather"]]}"#;
    let (a, off) = Registration::new(opts).unwrap();
    let (_b, on) = Registration::new(r#"{"id":73,"disabled":[]}"#).unwrap();
    assert!(Registration::new(opts).is_err());
    assert!(!off.select(Rules::MlxPackedGather));
    assert!(on.select(Rules::MlxPackedGather));
    let off = std::thread::spawn(|| payload(72).unwrap()).join().unwrap();
    assert_ne!(off, payload(73).unwrap());
    drop(a);
    assert!(payload(72).is_none());
    assert!(Registration::new(opts).is_ok());
}

pub(crate) fn packed_rule(node: &crate::engine::NodeDesc) -> nxrt_optimizer::ablation::Fusion {
    match node.op_type.as_str() {
        "GroupedMatMul" => Rules::MlxPackedGrouped,
        "Conv" => Rules::MlxPackedConv,
        "Gather" => Rules::MlxPackedGather,
        _ => Rules::MlxPackedMatMul,
    }
}

/// A plugin diagnostic session qualifies its first successful execution.
/// Keep the transaction on the owning plan, including across TopK retries.
/// No repeated collection or unbounded log during timed samples.
pub(crate) struct ExecutionProof {
    destination: Ablation,
    pending: Ablation,
    ranges: Vec<std::ops::Range<usize>>,
    dispatches: Vec<(nxrt_optimizer::ablation::Fusion, &'static str)>,
    route: &'static str,
    regional_candidate: bool,
}

impl ExecutionProof {
    pub(crate) fn new(destination: &Ablation, pending: Ablation, regional_candidate: bool) -> Self {
        Self {
            destination: destination.clone(),
            pending,
            regional_candidate,
            ranges: Vec::new(),
            dispatches: Vec::new(),
            route: "eager",
        }
    }
    pub(crate) fn route(&mut self, route: &'static str) {
        self.route = route;
        self.ranges.clear();
        self.dispatches.clear();
    }
    pub(crate) fn dispatch(
        &mut self,
        rule: nxrt_optimizer::ablation::Fusion,
        kernel: &'static str,
    ) {
        self.dispatches.push((rule, kernel));
    }
    pub(crate) fn applied(&mut self, range: std::ops::Range<usize>) {
        self.ranges.push(range);
    }
    pub(crate) fn commit(self, nodes: &[crate::engine::NodeDesc]) {
        // Eligibility alone cannot distinguish capture from eager replay.
        if self.route == "eager"
            && self.regional_candidate
            && self.pending.propose(Rules::MlxRegional)
            && !self.ranges.is_empty()
        {
            self.pending.changed(Rules::MlxRegional);
        }
        // A certificate alone does not prove which implementation ran.
        // Opaque captures without a handler receipt remain unverified.
        for (rule, _) in &self.dispatches {
            self.pending.changed(rule.clone());
        }
        self.pending.compiled_partition(
            std::iter::once(format!("path/{}", self.route))
                .chain(
                    self.ranges
                        .iter()
                        .map(|r| format!("capture/{}..{}", r.start, r.end)),
                )
                .chain(
                    self.dispatches
                        .iter()
                        .map(|(rule, kernel)| format!("{}/{}", rule.key().1, kernel)),
                )
                .chain(
                    nodes
                        .iter()
                        .map(|node| format!("{}::{}", node.domain, node.op_type)),
                ),
        );
        self.destination.publish(self.pending);
    }
}

#[test]
fn capture_evidence_requires_applied_regions_in_the_successful_attempt() {
    let on = Ablation::default().observed();
    let mut retry = ExecutionProof::new(&on, on.staged(), true);
    retry.applied(0..4);
    retry.dispatch(Rules::MlxPackedMatMul, "matvec");
    retry.route("eager");
    assert!(on.partitions().is_empty());
    retry.commit(&[]);
    assert_eq!(on.snapshot()[&Rules::MlxRegional].changed, 0);
    let mut actual = ExecutionProof::new(&on, on.staged(), true);
    assert!(!on.snapshot().contains_key(&Rules::MlxPackedMatMul));
    actual.applied(1..3);
    actual.commit(&[]);
    assert_eq!(on.snapshot()[&Rules::MlxRegional].changed, 1);
    assert_eq!(on.partitions()[1], ["path/eager", "capture/1..3"]);
    let off = Ablation::default().without([Rules::MlxRegional]).observed();
    ExecutionProof::new(&off, off.staged(), true).commit(&[]);
    assert_eq!(off.snapshot()[&Rules::MlxRegional].skipped, 1);
    let mut bypass = ExecutionProof::new(&off, off.staged(), true);
    bypass.route("decode");
    bypass.commit(&[]);
    assert_eq!(off.snapshot()[&Rules::MlxRegional].skipped, 1);
}

#[test]
fn catalog_covers_every_registered_standard_pass() {
    let catalog = Rules::catalog();
    let mut passes = nxrt_optimizer::standard_fusion_passes_with_rules(
        nxrt_optimizer::StandardOpFusion::default(),
    );
    let policy = Ablation::default().observed();
    policy.register(&mut passes);
    for pass in passes {
        let name = pass.name();
        if let Some(rule) = nxrt_optimizer::ablation::Fusion::RULES
            .iter()
            .find(|r| r.key().1 == name)
        {
            assert!(
                catalog.iter().any(|entry| entry.key() == rule.key()),
                "missing {name}"
            );
        }
    }
}
