//! Discover the selected provider before building either experiment arm.
use super::*;
use nxrt_ep_api::abi::extensions::{FusionDiagnosticsV1, ResolvedPluginExtensions};
use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicU64, Ordering},
};

pub(super) fn instance_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

struct Plugin {
    _library: libloading::Library,
    query: FusionDiagnosticsV1,
}
impl Plugin {
    fn read(&self, id: u64) -> Result<Vec<u8>> {
        // SAFETY: the trusted library stays loaded in self. A null buffer
        // probes the required size under the negotiated V1 contract.
        let len = unsafe { (self.query)(id, std::ptr::null_mut(), 0) };
        ensure!(
            len != usize::MAX,
            "plugin rejected diagnostics request {id}, check the session ID and plugin version"
        );
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len)?;
        bytes.resize(len, 0);
        // SAFETY: bytes is writable for the full advertised length.
        let actual = unsafe { (self.query)(id, bytes.as_mut_ptr(), len) };
        ensure!(
            actual == len,
            "diagnostic snapshot changed during read, query a quiescent session"
        );
        Ok(bytes)
    }
}
pub(super) struct Catalog {
    pub rules: Vec<Fusion>,
    plugin: Option<Plugin>,
}
fn decode(bytes: &[u8]) -> Result<Vec<Fusion>> {
    let rows: Vec<(String, String, String, String, String)> =
        serde_json::from_slice(bytes).context("invalid V1 fusion catalog")?;
    Ok(rows
        .into_iter()
        .map(|(o, n, g, fo, f)| {
            let parent = (o != fo || n != f).then_some((fo, f));
            Fusion::owned(o, n, g, parent)
        })
        .collect())
}
fn validate(rules: &[Fusion]) -> Result<()> {
    let mut keys = BTreeSet::new();
    for rule in rules {
        let (owner, name, group) = rule.descriptor();
        ensure!(
            !owner.is_empty() && !name.is_empty() && keys.insert(rule.key()),
            "empty or duplicate fusion ID {owner}/{name}"
        );
        ensure!(
            rule.optional() || matches!(group, "opaque" | "required" | "cleanup"),
            "unknown fusion role {group} on {owner}/{name}"
        );
    }
    for rule in rules {
        ensure!(
            rules
                .iter()
                .any(|r| r.key() == rule.family() && r.key() == r.family()),
            "unresolved fusion family {:?} of {:?}",
            rule.family(),
            rule.key()
        );
    }
    Ok(())
}

impl Catalog {
    pub(super) fn dynamic(&self) -> bool {
        self.plugin.is_some()
    }
    pub(super) fn discover(args: &Args) -> Result<Self> {
        let mut plugin = None;
        let rules = match args.ep.as_str() {
            "cpu" if !args.plugin => nxrt_ep_cpu::fusion::Rules::catalog(),
            "qnn" if !args.plugin => nxrt_ep_qnn::fusion::Rules::catalog(),
            #[cfg(feature = "ablate-cuda")]
            "cuda" if !args.plugin => nxrt_ep_cuda::fusion::Rules::catalog(),
            #[cfg(feature = "ablate-drift")]
            "drift" if !args.plugin => nxrt_ep_drift::fusion::Rules::catalog(),
            #[cfg(all(feature = "ablate-amdgpu", target_os = "linux"))]
            "amdgpu" if !args.plugin => nxrt_ep_amdgpu::fusion::Rules::catalog(),
            #[cfg(all(feature = "ablate-ane", target_os = "macos", target_arch = "aarch64"))]
            "ane" if !args.plugin => nxrt_ep_ane::fusion::Rules::catalog(),
            ep if args.plugin || ep == "mlx" => {
                let path = args
                    .library
                    .as_deref()
                    .context("provide --library for a trusted diagnostic plugin")?;
                // SAFETY: the operator explicitly selected the native plugin.
                // Its callbacks remain tied to the live library below.
                let (lib, ext) = unsafe {
                    let lib = libloading::Library::new(path)?;
                    let ext = ResolvedPluginExtensions::from_library(path, &lib)?;
                    (lib, ext)
                };
                let query = ext
                    .fusion_diagnostics
                    .context("plugin has no V1 fusion diagnostics, use a diagnostic build")?;
                let p = Plugin {
                    _library: lib,
                    query,
                };
                let rules = decode(&p.read(0)?)?;
                plugin = Some(p);
                rules
            }
            ep => bail!(
                "no diagnostic adapter for {ep} in this build, enable its feature or supply --plugin --library"
            ),
        };
        validate(&rules)?;
        Ok(Self { rules, plugin })
    }

    pub(super) fn import(&self, policy: &Ablation, id: u64) -> Result<()> {
        let Some(p) = &self.plugin else { return Ok(()) };
        type Row = (String, String, usize, usize, usize, usize);
        let (rows, partitions): (Vec<Row>, Vec<Vec<String>>) =
            serde_json::from_slice(&p.read(id)?).context("invalid V1 fusion report")?;
        let mut seen = BTreeSet::new();
        for partition in partitions {
            policy.compiled_partition(partition.into_iter());
        }
        for (o, n, attempts, proposals, changed, skipped) in rows {
            let rule = self
                .rules
                .iter()
                .find(|r| r.key() == (&o, &n))
                .with_context(|| format!("unregistered rule {o}/{n} in plugin report"))?;
            ensure!(
                seen.insert(rule.key()),
                "duplicate rule {o}/{n} in plugin report"
            );
            policy.import_counts(
                rule.clone(),
                nxrt_optimizer::ablation::Counts {
                    attempts,
                    proposals,
                    changed,
                    skipped,
                },
            );
        }
        Ok(())
    }
}

#[test]
fn shared_rules_satisfy_the_same_catalog_contract_as_plugins() {
    validate(Fusion::RULES).unwrap();
}

#[test]
fn independent_plugin_rules_use_owned_descriptors() {
    let input = br#"[["vendor","custom","compiler","vendor","custom"]]"#;
    let mut rules = decode(input).unwrap();
    validate(&rules).unwrap();
    assert!(!Ablation::default().without(rules.clone()).allows(&rules[0]));
    rules.push(rules[0].clone());
    assert!(validate(&rules).is_err());
    assert!(validate(&decode(br#"[["ep","bad","private","ep","absent"]]"#).unwrap()).is_err());
}
