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
pub(crate) static DIAGNOSTICS: nxrt_optimizer::ablation::Diagnostics =
    nxrt_optimizer::ablation::Diagnostics::new(Rules::catalog, Rules::RULES);

/// # Safety
/// A non-null output must be writable for capacity bytes.
pub(crate) unsafe extern "C" fn query(id: u64, out: *mut u8, capacity: usize) -> usize {
    // SAFETY: forward the V1 caller's output contract.
    unsafe {
        nxrt_ep_api::abi::extensions::respond_fusion_diagnostics(out, capacity, || {
            DIAGNOSTICS.payload(id)
        })
    }
}
#[test]
fn diagnostic_lifetime_is_bound_to_the_ep() {
    let opts = r#"{"id":72,"disabled":[["mlx","MlxPackedGather"]]}"#;
    let (a, off) = DIAGNOSTICS.register(opts).unwrap();
    let (_b, on) = DIAGNOSTICS.register(r#"{"id":73,"disabled":[]}"#).unwrap();
    assert!(DIAGNOSTICS.register(opts).is_err());
    assert!(!off.select(Rules::MlxPackedGather));
    assert!(on.select(Rules::MlxPackedGather));
    let off = std::thread::spawn(|| DIAGNOSTICS.payload(72).unwrap())
        .join()
        .unwrap();
    assert_ne!(off, DIAGNOSTICS.payload(73).unwrap());
    drop(a);
    assert!(DIAGNOSTICS.payload(72).is_none());
    assert!(DIAGNOSTICS.register(opts).is_ok());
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
