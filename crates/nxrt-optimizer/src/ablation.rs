//! Optional, instance-local diagnostics. Providers own their private rules.
mod diagnostics;
pub use diagnostics::{Diagnostics, Registration};
use nxrt_ir::Graph;
use nxrt_ir::graph_rewrite::{
    ClosedReplacement, DeviceClosedReplacement, FusionBoundary, OptimizationPass, PassContext,
    Result,
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

type Text = Cow<'static, str>;

/// Built-ins borrow static strings. A dynamic provider's descriptors own
/// their strings so unloading the plugin cannot invalidate a report.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fusion {
    owner: Text,
    name: Text,
    group: Text,
    parent: Option<(Text, Text)>,
}

impl Fusion {
    pub const fn new(
        owner: &'static str,
        name: &'static str,
        group: &'static str,
        parent: Option<(&'static str, &'static str)>,
    ) -> Self {
        Self {
            owner: Cow::Borrowed(owner),
            name: Cow::Borrowed(name),
            group: Cow::Borrowed(group),
            parent: match parent {
                Some((o, n)) => Some((Cow::Borrowed(o), Cow::Borrowed(n))),
                None => None,
            },
        }
    }
    pub fn owned(
        owner: String,
        name: String,
        group: String,
        parent: Option<(String, String)>,
    ) -> Self {
        Self {
            owner: owner.into(),
            name: name.into(),
            group: group.into(),
            parent: parent.map(|(o, n)| (o.into(), n.into())),
        }
    }
    pub fn descriptor(&self) -> (&str, &str, &str) {
        (&self.owner, &self.name, &self.group)
    }
    pub fn key(&self) -> (&str, &str) {
        (&self.owner, &self.name)
    }
    pub fn family(&self) -> (&str, &str) {
        self.parent.as_ref().map_or(self.key(), |(o, n)| (o, n))
    }
    pub fn optional(&self) -> bool {
        matches!(
            self.group.as_ref(),
            "private" | "compiler" | "family" | "standard" | "packed" | "portable"
        )
    }
    pub fn named(name: &str) -> Option<Self> {
        Self::RULES.iter().find(|r| r.name == name).cloned()
    }
}

/// A provider declares its own namespace and the exact shared passes it runs.
/// This generates both the selectors and the discoverable inventory.
#[macro_export]
macro_rules! fusion_rules {
    ($rules:ident, $owner:literal, [$($shared:ident),* $(,)?]; $($id:ident,$name:literal,$group:literal $(,($parent:literal,$family:literal))?;)*)=>{
        pub struct $rules;
        #[allow(non_upper_case_globals)]
        impl $rules {
            $(pub const $id:$crate::ablation::Fusion=$crate::ablation::Fusion::new($owner,$name,$group,$crate::fusion_rules!(@parent $( $parent,$family )?));)*
            pub const RULES:&'static [$crate::ablation::Fusion]=&[$(Self::$id,)*];
            pub fn catalog()->Vec<$crate::ablation::Fusion>{
                let mut entries=Self::RULES.to_vec();
                $(entries.push($crate::ablation::Fusion::$shared);)*
                $crate::ablation::include_families(&mut entries);
                entries
            }
        }
    };
    (@parent)=>{None};
    (@parent $owner:literal,$name:literal)=>{Some(($owner,$name))};
}

/// Include parents needed for family controls, without advertising an
/// unimplemented parent as a separately selectable rewrite.
#[doc(hidden)]
pub fn include_families(entries: &mut Vec<Fusion>) {
    for i in 0..entries.len() {
        let key = entries[i].family();
        if !entries.iter().any(|entry| entry.key() == key) {
            let mut family = Fusion::RULES
                .iter()
                .find(|entry| entry.key() == key)
                .expect("declare a known family in the provider catalog")
                .clone();
            family.group = Cow::Borrowed("family");
            entries.push(family);
        }
    }
}

macro_rules! portable_rules {
    ($($id:ident,$name:literal,$group:literal $(,($parent:literal,$family:literal))?;)*)=>{
        #[allow(non_upper_case_globals)]
        impl Fusion {
            $(pub const $id:Self=Self::new("shared",$name,$group,crate::fusion_rules!(@parent $( $parent,$family )?));)*
            pub const RULES:&'static [Self]=&[$(Self::$id,)*];
        }
    }
}

portable_rules! {
    SpecializeGgufFunctions, "specialize_gguf_functions", "required";
    PackedSwiGlu, "PackedSwiGlu", "family";
    PackedSibling, "PackedSibling", "family";
    PackedShortConv, "PackedShortConv", "family";
    PackedEpilogue, "PackedEpilogue", "family";
    LinearAttention, "LinearAttention", "standard";
    Attention, "Attention", "standard";
    RotaryEmbedding, "RotaryEmbedding", "standard";
    LayerNormalization, "LayerNormalization", "standard";
    RmsNormalization, "RmsNormalization", "standard";
    Gelu, "Gelu", "standard";
    Activation, "Activation", "standard";
    LocalSwish, "LocalSwish", "standard", ("shared", "Activation");
    Gate, "Gate", "standard";
    Projection, "Projection", "standard";
    BlockProjection, "BlockProjectionFusion", "packed";
    SelectedExperts, "SelectedExpertsFusion", "packed";
    GroupedAttention, "GroupedAttentionFusion", "portable";
    AffineMatMul, "AffineMatMulFusion", "packed";
    PackedGather, "DequantizePackedGatherFusion", "packed";
    PackedGrouped, "QuantizedGroupedFusion", "packed";
    PackedMatMul, "PackedMatMulFusion", "packed";
    ParallelPacked, "ParallelPackedMatMulFusion", "packed";
    PackedBias, "PackedBiasEpilogue", "packed";
    PackedGroupedSwiGlu, "PackedGroupedSwiGluFusion", "packed";
    AffineGather, "AffineGatherFusion", "portable";
    GroupedMatMulTranspose, "GroupedMatMulTransposeFusion", "portable";
    RoutedMoe, "RoutedMoeFusion", "portable";
    SoftmaxFirstMoe, "SoftmaxFirstMoeFusion", "portable";
    RankHistogramLookup, "RankHistogramLookup", "portable";
    ChannelBias, "ChannelBiasFusion", "portable", ("shared", "Projection");
    LinearAttentionReadout, "LinearAttentionReadoutFusion", "portable", ("shared", "LinearAttention");
    StreamAttention, "StreamAttentionFusion", "portable", ("shared", "LinearAttention");
    PackedGroupedArithmeticStamp, "PackedGroupedArithmeticStamp", "required";
    StandardBlockQuantizedQdqLowering, "StandardBlockQuantizedQdqLowering", "required";
    SoftmaxFirstMoeExpansion, "SoftmaxFirstMoeExpansion", "required";
    ConvFilterFolding, "ConvFilterFolding", "cleanup";
    CompactExpand, "CompactExpand", "cleanup";
    ShareExpressions, "ShareExpressions", "cleanup";
    MicrosoftDomainLowering, "MicrosoftDomainLowering", "cleanup";
    ConstantFolding, "ConstantFolding", "cleanup";
    DeadNodeElimination, "DeadNodeElimination", "cleanup";
    SimplifyViews, "SimplifyViews", "cleanup";
    OpAttention, "OpFusion.Attention", "portable", ("shared", "Attention");
    OpLayerNorm, "OpFusion.LayerNorm", "portable", ("shared", "LayerNormalization");
    OpGelu, "OpFusion.Gelu", "portable", ("shared", "Gelu");
    OpMatMulBias, "OpFusion.MatMul+Bias", "portable", ("shared", "Projection");
    OpMatMulBiasRelu, "OpFusion.MatMul+Bias+Relu", "portable", ("shared", "Projection");
}

/// Discovery proposals can be rejected later. A changed pass invocation is
/// counted once, irrespective of how many nodes its rewrite replaces.
#[derive(Default, Clone, Debug)]
pub struct Counts {
    pub attempts: usize,
    pub proposals: usize,
    pub changed: usize,
    pub skipped: usize,
}

#[derive(Default, Debug)]
struct Report {
    counts: BTreeMap<Fusion, Counts>,
    partitions: Vec<Vec<String>>,
}

#[derive(Clone, Debug, Default)]
pub struct Ablation {
    all: bool,
    disabled: BTreeSet<Fusion>,
    families: BTreeSet<Fusion>,
    registered: &'static [Fusion],
    report: Option<Arc<Mutex<Report>>>,
}

impl Ablation {
    pub const ALL: Self = Self {
        all: true,
        disabled: BTreeSet::new(),
        families: BTreeSet::new(),
        registered: &[],
        report: None,
    };
    pub fn without(mut self, rules: impl IntoIterator<Item = Fusion>) -> Self {
        self.families.extend(rules);
        self
    }
    pub fn with_registry(mut self, registered: &'static [Fusion]) -> Self {
        self.registered = registered;
        self
    }
    /// Resolve the same descriptor used by register when a closed-region
    /// adapter confirms which of a pass's proposals reached compilation.
    pub fn registered_pass(&self, name: &str) -> Option<Fusion> {
        self.registered
            .iter()
            .find(|r| r.name == name)
            .cloned()
            .or_else(|| Fusion::named(name))
    }
    /// Disable only the requested sites. Family alternatives remain eligible.
    pub fn without_exact(mut self, rules: impl IntoIterator<Item = Fusion>) -> Self {
        self.disabled.extend(rules);
        self
    }
    /// A fresh collector per compilation arm. Only clones share this report.
    pub fn observed(mut self) -> Self {
        self.report = Some(Default::default());
        self
    }
    /// Isolate speculative compilation. Dropping this policy discards every
    /// event, including successful inner rewrites of a rejected partition.
    pub fn staged(&self) -> Self {
        let mut stage = self.clone();
        stage.report = self.report.as_ref().map(|_| Default::default());
        stage
    }
    pub fn observing(&self) -> bool {
        self.report.is_some()
    }
    /// Publish only after backend compilation has accepted the executable.
    pub fn publish(&self, stage: Self) {
        let (Some(dst), Some(src)) = (&self.report, stage.report) else {
            return;
        };
        assert!(
            !Arc::ptr_eq(dst, &src),
            "publish a distinct compilation stage"
        );
        let pending = std::mem::take(&mut *src.lock().unwrap());
        let mut dst = dst.lock().unwrap();
        for (rule, counts) in pending.counts {
            let total = dst.counts.entry(rule).or_default();
            total.attempts += counts.attempts;
            total.proposals += counts.proposals;
            total.changed += counts.changed;
            total.skipped += counts.skipped;
        }
        dst.partitions.extend(pending.partitions);
    }
    /// Import one session snapshot across a dynamic plugin boundary.
    pub fn import_counts(&self, rule: Fusion, counts: Counts) {
        self.record(rule, |c| *c = counts)
    }
    pub fn snapshot(&self) -> BTreeMap<Fusion, Counts> {
        self.report
            .as_ref()
            .map(|r| r.lock().unwrap().counts.clone())
            .unwrap_or_default()
    }
    /// Record only the committed plan. Tentative rewrites are not evidence.
    pub fn compiled_partition(&self, ops: impl Iterator<Item = String>) {
        if let Some(report) = &self.report {
            let ops = ops.collect();
            report.lock().unwrap().partitions.push(ops);
        }
    }
    pub fn partitions(&self) -> Vec<Vec<String>> {
        self.report
            .as_ref()
            .map(|r| r.lock().unwrap().partitions.clone())
            .unwrap_or_default()
    }
    fn record(&self, rule: Fusion, update: impl FnOnce(&mut Counts)) {
        if let Some(report) = &self.report {
            update(report.lock().unwrap().counts.entry(rule).or_default());
        }
    }
    pub fn allows(&self, rule: &Fusion) -> bool {
        !rule.optional()
            || (!self.all
                && !self.disabled.contains(rule)
                && !self
                    .families
                    .iter()
                    .any(|r| r.key() == rule.key() || r.key() == rule.family()))
    }
    pub fn enter(&self, rule: Fusion) -> bool {
        let enabled = self.allows(&rule);
        self.record(rule, |c| {
            if enabled {
                c.attempts += 1
            } else {
                c.skipped += 1
            }
        });
        enabled
    }
    pub fn changed(&self, rule: Fusion) {
        self.record(rule, |c| c.changed += 1);
    }
    /// Used by compilers that recognize a candidate before selecting a kernel.
    pub fn propose(&self, rule: Fusion) -> bool {
        self.record(rule.clone(), |c| c.proposals += 1);
        self.enter(rule)
    }
    pub fn select(&self, rule: Fusion) -> bool {
        if !self.propose(rule.clone()) {
            return false;
        }
        self.changed(rule);
        true
    }
    pub fn register(&self, passes: &mut Vec<Box<dyn OptimizationPass>>) {
        if !self.all
            && self.disabled.is_empty()
            && self.families.is_empty()
            && self.report.is_none()
        {
            return;
        }
        *passes = std::mem::take(passes)
            .into_iter()
            .filter_map(|pass| {
                let Some(rule) = self.registered_pass(pass.name()) else {
                    return Some(pass);
                };
                if !self.allows(&rule) {
                    self.record(rule, |c| c.skipped += 1);
                    return None;
                }
                if self.report.is_none() {
                    return Some(pass);
                }
                Some(Box::new(Observed {
                    pass,
                    policy: self.clone(),
                    rule,
                }) as Box<dyn OptimizationPass>)
            })
            .collect();
    }
    pub fn run(
        &self,
        pass: &dyn OptimizationPass,
        graph: &mut Graph,
        ctx: &PassContext,
    ) -> Result<()> {
        let Some(rule) = self.registered_pass(pass.name()) else {
            return pass.run(graph, ctx);
        };
        if !self.enter(rule.clone()) {
            return Ok(());
        }
        if self.report.is_none() {
            return pass.run(graph, ctx);
        }
        let before: Vec<_> = graph
            .nodes()
            .values()
            .map(|n| (n.id(), n.domain().to_owned(), n.op_type.clone()))
            .collect();
        pass.run(graph, ctx)?;
        if before.len() != graph.num_nodes()
            || before.iter().any(|(id, domain, op)| {
                graph
                    .nodes()
                    .get(*id)
                    .is_none_or(|n| n.domain() != domain || n.op_type != *op)
            })
        {
            self.changed(rule);
        }
        Ok(())
    }
}

struct Observed {
    pass: Box<dyn OptimizationPass>,
    policy: Ablation,
    rule: Fusion,
}
impl OptimizationPass for Observed {
    fn name(&self) -> &str {
        self.pass.name()
    }
    fn set_fusion_boundary(&mut self, boundary: FusionBoundary) {
        self.pass.set_fusion_boundary(boundary)
    }
    fn run(&self, g: &mut Graph, ctx: &PassContext) -> Result<()> {
        self.policy.run(self.pass.as_ref(), g, ctx)
    }
    fn closed_replacements(&self, g: &Graph) -> Result<Vec<ClosedReplacement>> {
        let r = self.pass.closed_replacements(g)?;
        self.policy
            .record(self.rule.clone(), |c| c.proposals += r.len());
        Ok(r)
    }
    fn closed_device_replacements(&self, g: &Graph) -> Result<Vec<DeviceClosedReplacement>> {
        let r = self.pass.closed_device_replacements(g)?;
        self.policy
            .record(self.rule.clone(), |c| c.proposals += r.len());
        Ok(r)
    }
    fn uses_owned_reshape_facts(&self) -> bool {
        self.pass.uses_owned_reshape_facts()
    }
    fn postconditions(&self, g: &Graph) -> Result<()> {
        self.pass.postconditions(g)
    }
}

pub fn builtin_patterns(domain: &str) -> impl Iterator<Item = Box<dyn OptimizationPass>> {
    struct Single(String, crate::OpFusion);
    impl OptimizationPass for Single {
        fn name(&self) -> &str {
            &self.0
        }
        fn run(&self, g: &mut Graph, ctx: &PassContext) -> Result<()> {
            self.1.run(g, ctx)
        }
    }
    crate::default_fusion_patterns(domain).into_iter().map(|p| {
        Box::new(Single(
            format!("OpFusion.{}", p.pattern_name()),
            crate::OpFusion::with_patterns(vec![p]),
        )) as Box<dyn OptimizationPass>
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    crate::fusion_rules! {
        Example,"example",[LocalSwish];
        ProjectionChild,"Child","private",("shared","Projection");
    }
    #[test]
    fn failed_compilation_does_not_leak_hits_or_plans() {
        let policy = Ablation::default().observed();
        let stage = policy.staged();
        assert!(stage.select(Example::ProjectionChild));
        stage.compiled_partition(["discard".into()].into_iter());
        drop(stage);
        assert!(policy.snapshot().is_empty() && policy.partitions().is_empty());
        for _ in 0..2 {
            let stage = policy.staged();
            assert!(stage.propose(Example::ProjectionChild));
            stage.compiled_partition(["fallback".into()].into_iter());
            policy.publish(stage);
        }
        let counts = &policy.snapshot()[&Example::ProjectionChild];
        assert_eq!(
            (counts.proposals, counts.changed, policy.partitions().len()),
            (2, 0, 2)
        );
    }

    #[test]
    fn family_control_works_without_an_observer() {
        let mut passes: Vec<_> = builtin_patterns("test.private").take(1).collect();
        let rule = Fusion::named(passes[0].name()).unwrap();
        Ablation::default().without([rule]).register(&mut passes);
        assert!(passes.is_empty());
    }

    #[test]
    fn registration_is_total_and_scoped() {
        for r in Fusion::RULES {
            assert_eq!(Fusion::named(r.descriptor().1), Some(r.clone()));
            assert_eq!(Ablation::ALL.allows(r), !r.optional());
            assert!(
                Fusion::RULES
                    .iter()
                    .any(|p| p.key() == r.family() && p.family() == p.key())
            );
        }
        let catalog = Example::catalog();
        assert!(catalog.contains(&Example::ProjectionChild));
        assert!(catalog.contains(&Fusion::LocalSwish));
        assert!(!catalog.contains(&Fusion::Attention));
        assert_eq!(
            catalog
                .iter()
                .filter(|r| r.descriptor().2 == "family")
                .count(),
            2
        );
        let single = Ablation::default().without_exact([Fusion::Projection]);
        assert!(!single.allows(&Fusion::Projection));
        assert!(single.allows(&Example::ProjectionChild));
        for p in builtin_patterns("test.private") {
            assert!(Fusion::named(p.name()).is_some(), "{}", p.name())
        }
        let policy = Ablation::default().without([Fusion::Projection]).observed();
        assert!(!policy.clone().select(Example::ProjectionChild));
        assert_eq!(policy.snapshot()[&Example::ProjectionChild].skipped, 1);
        assert!(Ablation::default().allows(&Example::ProjectionChild));
        assert!(policy.observed().snapshot().is_empty());
    }
}
