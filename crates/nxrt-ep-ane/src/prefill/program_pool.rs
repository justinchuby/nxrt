use super::*;

pub(super) struct Program {
    pub(super) procedure: Arc<Procedure>,
    pub(super) input: ane::TensorData,
    pub(super) outputs: Box<[ane::TensorData]>,
    pub(super) path: Path,
}

pub(super) enum Path {
    Single,
    Outputs(Arc<parallel::Branch>, Arc<Mutex<parallel::Worker>>),
    Contraction(Arc<parallel::Branch>, Arc<Mutex<parallel::Worker>>),
    Pipeline(pipeline::Pipeline),
}

impl Program {
    pub(super) fn run(&self) -> Result<()> {
        let exe = &self.procedure.executable;
        match &self.path {
            Path::Single => parallel::run(exe, &self.input, &self.outputs),
            Path::Pipeline(_) => Err(error(
                "missing ANE pipeline row schedule. Execute the entire prefill region",
            )),
            Path::Outputs(peer, worker) | Path::Contraction(peer, worker) => {
                let cut = self.outputs.len() - peer.outputs.len();
                worker
                    .lock()
                    .map_err(|_| error("ANE projection worker poisoned. Reload the session"))?
                    .join(peer, || {
                        parallel::run(exe, &self.input, &self.outputs[..cut])
                    })?;
                Ok(())
            }
        }
    }
}

// Address identity is valid only while all original owners are retained.
// A provider has one tile policy, independent of executor shape-cache eviction.
#[derive(Clone, Hash, Eq, PartialEq)]
pub(super) struct BankKey {
    pub(super) banks: Box<[(usize, usize)]>,
    pub(super) op: Operation,
    pub(super) dimensions: [usize; 2],
}

impl BankKey {
    pub(super) fn new(region: &Region, banks: &[nxrt_ir::TensorBytes]) -> Self {
        Self {
            banks: banks
                .iter()
                .map(|b| (b.as_ptr() as usize, b.len()))
                .collect(),
            dimensions: [region.k, region.n],
            op: region.op.clone(),
        }
    }
}

pub(super) struct LocalProgram {
    // A sibling may have mapped identical bytes at a different address.
    // Retain this mapping for the full lifetime of the local address key.
    pub(super) _owners: Arc<[nxrt_ir::TensorBytes]>,
    pub(super) program: Arc<SharedProgram>,
}

#[derive(Default)]
pub(super) struct PoolEntries {
    pub(super) banks: HashMap<nxrt_ir::NodeId, (BankKey, Arc<SharedProgram>)>,
    pub(super) pipeline_limit: usize,
    pub(super) pipelines: usize,
    pub(super) worker: Option<Arc<Mutex<parallel::Worker>>>,
}

/// Scope to one model and tile policy. No process-global pointers or KV.
#[derive(Default)]
pub struct ProgramPool {
    pub(super) pairing: Option<Pairing>,
    pub(super) entries: Arc<Mutex<PoolEntries>>,
    pub(super) aliases: Option<HashMap<nxrt_ir::NodeId, nxrt_ir::NodeId>>,
}

#[derive(Clone)]
pub(super) struct Pairing {
    pub(super) wait: std::time::Duration,
    pub(super) active: Arc<AtomicUsize>,
}

pub(super) enum PoolMode {
    Serial,
    Shared,
    Pipeline {
        rank: usize,
        schedule: parallel::Schedule,
    },
}

impl ProgramPool {
    /// Reserve up to this many extra programs for profitable prefill FFNs
    /// across all siblings and prefix views. One worker per program set.
    pub fn with_prefill_pipelines(extra: std::num::NonZeroUsize) -> Self {
        Self {
            entries: Arc::new(Mutex::new(PoolEntries {
                pipeline_limit: extra.get(),
                ..Default::default()
            })),
            ..Default::default()
        }
    }

    /// A shorter optimized prefix may renumber its final projection.
    /// Positions propose a correspondence only. Binding still verifies
    /// the actual immutable banks, geometry and phase before sharing.
    pub fn prefix_view(
        &self,
        owner: &[(u32, std::num::NonZeroUsize)],
        local: &[(u32, std::num::NonZeroUsize)],
    ) -> Result<Self> {
        if self.aliases.is_some()
            || self.pairing.is_some()
            || local.is_empty()
            || local.len() > owner.len()
        {
            return Err(error(
                "ANE prefix sharing needs a nonempty subset of an unpaired root pool. Recalibrate the cuts",
            ));
        }
        let mut aliases = HashMap::new();
        for (&(id, bytes), &(target, funded)) in local.iter().zip(owner) {
            if bytes != funded
                || aliases
                    .insert(nxrt_ir::NodeId(id), nxrt_ir::NodeId(target))
                    .is_some()
            {
                return Err(error(format!(
                    "ANE prefix node {id} repeats or differs in size from funded node {target}. Recalibrate both cuts"
                )));
            }
        }
        Ok(Self {
            entries: self.entries.clone(),
            aliases: Some(aliases),
            pairing: None,
        })
    }

    /// A serving owner holds a credit only for a single-row prefix forward.
    pub fn active_decoders(&self) -> Option<&AtomicUsize> {
        self.pairing.as_ref().map(|p| p.active.as_ref())
    }

    /// Permit two owners of this model to combine compatible decode rows.
    pub fn with_decode_pairing(wait_us: std::num::NonZeroU16) -> Self {
        Self {
            pairing: Some(Pairing {
                wait: std::time::Duration::from_micros(wait_us.get().into()),
                active: Arc::default(),
            }),
            ..Self::default()
        }
    }

    pub(super) fn bind(
        &self,
        node: nxrt_ir::NodeId,
        key: &BankKey,
        mut candidate: SharedProgram,
        mode: PoolMode,
    ) -> Result<Arc<SharedProgram>> {
        let node = match &self.aliases {
            Some(map) => *map.get(&node).ok_or_else(|| {
                error(format!(
                    "unfunded ANE prefix node {node:?}. Recalibrate the shorter prefix"
                ))
            })?,
            None => node,
        };
        let mut entries = self
            .entries
            .lock()
            .map_err(|_| error("ANE program pool poisoned; reload the model"))?;
        if let Some((prior, program)) = entries.banks.get(&node) {
            if matches!(mode, PoolMode::Serial) && program.compiled.split.is_some() {
                return Err(error(
                    "serial ANE worker cannot reuse a pipelined program. Use a separate program pool",
                ));
            }
            // Compare bytes at most once per local mapping, never per token.
            if prior.dimensions != key.dimensions
                || prior.op != key.op
                || program.tile != candidate.tile
                || program.exact_prefill != candidate.exact_prefill
                || program.blockwise != candidate.blockwise
                || program.decode != candidate.decode
                || program.pairing.is_some() != candidate.pairing.is_some()
                || (prior.banks != key.banks && program.banks != candidate.banks)
            {
                return Err(error(format!(
                    "ANE sibling node {node:?} changed weights, geometry or phase policy; use a separate program pool"
                )));
            }
            // Unpaired workers can run different layers concurrently. Keep
            // their writable views local even when the executable is shared.
            if candidate.pairing.is_none() {
                candidate.compiled = program.compiled.clone();
                return Ok(Arc::new(candidate));
            }
            return Ok(program.clone());
        }
        // Freeze the schedule on first binding, under the same lock as
        // weight identity. Siblings cannot consume a second slot or compile
        // another copy when their first prompt has a different length.
        if let PoolMode::Pipeline { rank, schedule } = mode
            && rank < entries.pipeline_limit
            && entries.pipelines < entries.pipeline_limit
        {
            let worker = match &entries.worker {
                Some(w) => w.clone(),
                None => entries
                    .worker
                    .insert(Arc::new(Mutex::new(parallel::Worker::new()?)))
                    .clone(),
            };
            candidate.compiled = Arc::new(CompiledBank {
                split: Some(parallel::Split { schedule, worker }),
                ..Default::default()
            });
            entries.pipelines += 1;
        }
        let program = Arc::new(candidate);
        entries.banks.insert(node, (key.clone(), program.clone()));
        Ok(program)
    }
}

pub(super) type SharedSurfaces = Arc<Mutex<Surfaces>>;

#[derive(Default)]
pub(super) struct LocalCache {
    pub(super) attention: HashMap<attention::Key, std::sync::Weak<Mutex<attention::Banks>>>,
    pub(super) worker: Option<Arc<Mutex<parallel::Worker>>>,
    pub(super) split_budget: usize,
    pub(super) split_banks: usize,
    pub(super) pending_splits: std::collections::HashSet<nxrt_ir::NodeId>,
    pub(super) banks: HashMap<BankKey, LocalProgram>,
    pub(super) surfaces: SharedSurfaces,
}

// Port zero is the input. Each output needs independent storage until
// publication. Keep the largest allocation seen per port for this worker.
// Previously bound views retain their original surface when a port grows.
pub(super) type Surfaces = [Option<ane::TensorData>; 1 + multi::MAX_BANKS];

pub(super) struct SharedProgram {
    pub(super) compiled: Arc<CompiledBank>,
    pub(super) surfaces: Option<SharedSurfaces>,
    pub(super) banks: Arc<[nxrt_ir::TensorBytes]>,
    // ANE requests mutate the same input and output surfaces. Serialize each
    // bank independently, including surface access on either side of the run.
    pub(super) programs: pair::Bank<Option<Vec<Program>>>,
    pub(super) pairing: Option<Pairing>,
    pub(super) tile: usize,
    pub(super) exact_prefill: Option<ExactPrefill>,
    pub(super) decode: bool,
    pub(super) blockwise: bool,
}

impl SharedProgram {
    // Always acquire after the bank. Keep the lease through publication,
    // including CPU consumers that read a result directly.
    pub(super) fn lock_surfaces(&self) -> Result<Option<std::sync::MutexGuard<'_, Surfaces>>> {
        self.surfaces
            .as_ref()
            .map(|s| {
                s.lock()
                    .map_err(|_| error("ANE surface cache poisoned; recreate the provider"))
            })
            .transpose()
    }
}

pub(super) fn decode_program(bank: &Option<Vec<Program>>, width: usize) -> Result<&Program> {
    bank.as_ref()
        .and_then(|programs| programs.iter().rev().find(|p| p.procedure.width == width))
        .ok_or_else(|| {
            error(format!(
                "missing {width}-row ANE procedure. Reload without pairing"
            ))
        })
}
