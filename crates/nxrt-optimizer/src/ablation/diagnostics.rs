//! Optional session-scoped fusion diagnostic catalogs and reports.
use super::{Ablation, Fusion};
use std::{collections::BTreeMap, sync::Mutex};

// The map only routes diagnostic queries. Selection and counters belong to
// the EP, regardless of which thread compiles or queries its partitions.
pub struct Diagnostics {
    live: Mutex<BTreeMap<u64, Ablation>>,
    catalog: fn() -> Vec<Fusion>,
    rules: &'static [Fusion],
}
/// Removing an EP also removes the route to its report. Each plugin owns
/// its own registry, even when multiple providers link the same optimizer.
pub struct Registration(&'static Diagnostics, u64);
impl Diagnostics {
    pub const fn new(catalog: fn() -> Vec<Fusion>, rules: &'static [Fusion]) -> Self {
        Self {
            live: Mutex::new(BTreeMap::new()),
            catalog,
            rules,
        }
    }

    pub fn register(
        &'static self,
        options: &str,
    ) -> Result<(Registration, Ablation), &'static str> {
        let options: serde_json::Value =
            serde_json::from_str(options).map_err(|_| "expected a JSON fusion request")?;
        let id = options["id"]
            .as_u64()
            .filter(|id| *id != 0)
            .ok_or("provide a nonzero fusion instance ID")?;
        let disabled: Vec<(String, String)> =
            serde_json::from_value(options["disabled"].clone())
                .map_err(|_| "provide disabled rules as pairs of owner and name")?;
        let catalog = (self.catalog)();
        let mut policy = Ablation::default().with_registry(self.rules).observed();
        for (owner, name) in disabled {
            let rule = catalog
                .iter()
                .find(|r| r.key() == (&owner, &name) && r.optional())
                .ok_or("unknown or mandatory rule, check the diagnostics catalog")?;
            policy = policy.without_exact([rule.clone()]);
        }
        let mut live = self
            .live
            .lock()
            .map_err(|_| "fusion diagnostics unavailable after panic")?;
        if live.contains_key(&id) {
            return Err("fusion instance ID in use, choose a fresh ID");
        }
        live.insert(id, policy.clone());
        Ok((Registration(self, id), policy))
    }
}
impl Drop for Registration {
    fn drop(&mut self) {
        if let Ok(mut live) = self.0.live.lock() {
            live.remove(&self.1);
        }
    }
}
impl Diagnostics {
    pub fn payload(&self, id: u64) -> Option<Vec<u8>> {
        if id == 0 {
            let rules = (self.catalog)();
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
            let policy = self.live.lock().ok()?.get(&id)?.clone();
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
}

#[test]
fn catalogs_do_not_share_session_ids_or_grant_required_controls() {
    const RULES: &[Fusion] = &[
        Fusion::new("sample", "tile", "compiler", None),
        Fusion::new("sample", "decode", "required", None),
    ];
    static A: Diagnostics = Diagnostics::new(|| RULES.to_vec(), RULES);
    static B: Diagnostics = Diagnostics::new(|| RULES.to_vec(), RULES);
    for bad in [
        r#"{"id":0,"disabled":[]}"#,
        r#"{"id":1,"disabled":[["sample","decode"]]}"#,
        r#"{"id":1,"disabled":[["another","tile"]]}"#,
    ] {
        assert!(A.register(bad).is_err());
    }
    let (guard, off) = A
        .register(r#"{"id":1,"disabled":[["sample","tile"]]}"#)
        .unwrap();
    let (_other, on) = B.register(r#"{"id":1,"disabled":[]}"#).unwrap();
    assert!(!off.select(RULES[0].clone()));
    assert!(on.select(RULES[0].clone()));
    assert_ne!(A.payload(1).unwrap(), B.payload(1).unwrap());
    drop(guard);
    assert!(A.payload(1).is_none());
    assert!(B.payload(1).is_some());
}
