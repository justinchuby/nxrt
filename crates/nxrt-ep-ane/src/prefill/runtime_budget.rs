//! Runtime prefill admission. Only specialization takes this lock. Programs
//! already bound to cached kernels are never evicted or charged twice.
use super::*;
use nxrt_ir::NodeId;
use std::sync::OnceLock;

#[derive(Default)]
pub struct RuntimeBudget(OnceLock<Mutex<Residency>>);

struct Residency {
    remaining: u64,
    reserve: Box<dyn FnMut(u64) -> std::result::Result<(), String> + Send>,
    resident: HashMap<NodeId, usize>,
    last_rows: Option<usize>,
}

impl RuntimeBudget {
    /// The first owner installs the memory authority. Sibling executors
    /// share that authority and its grants for the lifetime of the pool.
    pub fn initialize(
        &self,
        bytes: std::num::NonZeroU64,
        reserve: impl FnMut(u64) -> std::result::Result<(), String> + Send + 'static,
    ) {
        self.0.get_or_init(|| {
            Mutex::new(Residency {
                remaining: bytes.get(),
                reserve: Box::new(reserve),
                resident: HashMap::new(),
                last_rows: None,
            })
        });
    }

    pub(super) fn allows(
        &self,
        graph: &Graph,
        node: &Node,
        region: &Region,
        profile: Profile,
        peer: Option<&packed::Prefill>,
    ) -> Result<bool> {
        let gain = |node: &Node, r: &Region| {
            profile.savings_us(node, r) - peer.map_or(0., |p| p.savings_us(profile, r))
        };
        if region.rows < profile.min_rows.get() || gain(node, region) <= 0. {
            return Ok(false);
        }
        let budget = self.0.get().ok_or_else(|| {
            error(
                "missing ANE runtime budget. Initialize the model memory authority before prefill",
            )
        })?;
        let mut state = budget
            .lock()
            .map_err(|_| error("ANE runtime budget poisoned. Reload the model"))?;
        if state.last_rows != Some(region.rows) && state.remaining > 0 {
            // Prefer incremental time saved per resident byte over the
            // cheapest alternative available for this actual prompt.
            let mut sizes = HashMap::new();
            let mut offers = vec![];
            for (id, n) in graph.nodes().iter() {
                if state.resident.contains_key(&id) || !profile.candidate(graph, n) {
                    continue;
                }
                let Some(r) = Region::from_graph(graph, n, region.rows) else {
                    continue;
                };
                let bytes = r.parameters() * 2;
                let saved = gain(n, &r);
                if bytes > 0 && bytes as u64 <= state.remaining && saved > 0. {
                    sizes.insert(id, bytes);
                    offers.push((id, saved / bytes as f64));
                }
            }
            let mut left = state.remaining;
            let mut additions = vec![];
            for (id, _) in parallel::ranked(offers) {
                let bytes = sizes[&id];
                if bytes as u64 <= left {
                    left -= bytes as u64;
                    additions.push((id, bytes));
                }
            }
            let delta = state.remaining - left;
            if delta > 0 {
                (state.reserve)(delta).map_err(error)?;
                state.resident.extend(additions);
                state.remaining = left;
            }
            state.last_rows = Some(region.rows);
        }
        match state.resident.get(&node.id()) {
            None => Ok(false),
            Some(&bytes) if bytes == region.parameters() * 2 => Ok(true),
            Some(_) => Err(error(format!(
                "ANE node {:?} changed resident size. Use a separate program pool for this graph",
                node.id()
            ))),
        }
    }
}
