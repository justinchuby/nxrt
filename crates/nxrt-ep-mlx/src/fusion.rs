//! Provider-local diagnostic descriptors for passes and direct compiler choices.
nxrt_optimizer::fusion_rules! {
    Rules, "mlx", [
        LinearAttention, Attention, RotaryEmbedding, LayerNormalization, RmsNormalization,
        Gelu, Activation, Gate, Projection,
    ];
    MlxPackedMatMul, "MlxPackedMatMul", "compiler";
    MlxPackedGather, "MlxPackedGather", "compiler";
    MlxPackedGrouped, "MlxPackedGrouped", "compiler";
    MlxQdq, "MlxQdq", "compiler";
    MlxLut4, "MlxLut4", "compiler";
    MlxPackedConv, "MlxPackedConv", "compiler";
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
